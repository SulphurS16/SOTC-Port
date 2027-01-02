//! The triangles, sorted for rays.

use crate::{Uploads, program, two};
use gpu::{Access, Buffer, Build, Commands, Gpu, Pipeline, Query, Tree, TreeBuild, Triangles};
use std::collections::{HashMap, VecDeque};

/// Where on the card the data lies now that the caller knows by an address of its own; None: nowhere any more. What it says holds for the frame that is being recorded.
///
/// (A mesh waits for its turn before it is sorted, and its data may be moved meanwhile. Until 0.1.5 meshes were known by where they lay when they were taken: on cards that move them, 8 GB and less, trees were made from
/// whatever lay there by then, of triangles across the whole land. The rays took 100 to 250 ms instead of half a one, for as long as the game ran, 2027-01-02.)
pub type Find = fn(u64) -> Option<u64>;

/// A mesh as an engine draws it, by the caller's own addresses (`Find`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mesh {
    /// The place (three floats) of the corner an index of 0 names, the bytes to the next one, how many there can be.
    pub corners: u64,
    pub step: u32,
    pub room: u32,
    /// The first of `count` indices, of 32 bits or 16.
    pub indices: u64,
    pub wide: bool,
    pub count: u32,
}
impl Mesh {
    /// `rows`: an address of the card's.
    fn triangles(&self, find: Find, rows: u64) -> Option<Triangles> {
        Some(Triangles { vertices: find(self.corners)?, stride: self.step, most: self.room.max(1) - 1, indices: find(self.indices)?, wide: self.wide, triangles: self.count / 3, opaque: true, rows })
    }
    pub fn good(&self) -> bool {
        self.count >= 3 && self.corners != 0 && self.indices != 0 && self.step >= 12
    }
}

/// A mesh that is kept.
struct Model {
    mesh: Mesh,
    tree: Option<Tree>,
    /// The question how small it can become.
    asked: Option<u32>,
    /// How many have taken it (`Scene::take`), and the frame it was placed in last by one that hasn't.
    users: u32,
    seen: u64,
    /// From this frame on it may be sorted: its corners are there by then.
    due: u64,
}

/// What a frame's rays are asked of.
#[derive(Clone, Copy, Debug, Default)]
pub struct Built {
    pub tree: u64,
    pub places: u32,
    /// Triangles that move within themselves, sorted for this frame.
    pub moving: u32,
    /// Sorted in this frame to be kept.
    pub new: u32,
}

/// Room for places the caller's program writes on the device (64 bytes each, `VkAccelerationStructureInstanceKHR`): where the first goes, where the word is that counts
/// them, how many there may be; and the list of trees by a mesh's number (their addresses, 0: not there).
#[derive(Clone, Copy, Debug)]
pub struct Room {
    pub places: u64,
    pub count: u64,
    pub most: u32,
    pub trees: u64,
}

/// Meshes there can be at a time.
const MODELS: u32 = 1 << 16;
/// Places the device's own program may fill at most.
const MOST: u32 = 1 << 17;
/// Frames a mesh nobody has taken stays without being placed.
const REST: u64 = 1200;

pub struct Scene {
    gpu: &'static Gpu,
    find: Find,
    place: Pipeline,
    uploads: Uploads,
    models: Vec<Option<Model>>,
    by_mesh: HashMap<Mesh, u32>,
    /// Numbers given back, and the frame that was in: a frame under way may still name them.
    free: VecDeque<(u64, u32)>,
    /// Trees' addresses by number, and those that changed.
    trees: Buffer,
    changed: Vec<u32>,
    wanted: VecDeque<u32>,
    frame: u64,
    /// So many triangles are sorted a frame to be kept, at least one mesh.
    pub budget: u32,
    // This frame's:
    entries: Vec<[u64; 2]>,
    /// Those not sorted yet: number and rows.
    standing: Vec<(u32, u64)>,
    moving: Vec<Triangles>,
    // Memory each frame works in:
    scratch: Option<Buffer>,
    places: Option<Buffer>,
    top: Option<(Tree, u32)>,
    moving_tree: Option<Tree>,
    /// How many places the caller's program filled, some frames ago: copies under way, and the last that came.
    counts: VecDeque<(gpu::Point, Buffer)>,
    idle: Vec<Buffer>,
    counted: u32,
    /// Trees this frame's places still name, given up for smaller copies: the pictures between it and the next look at them, too.
    old: Vec<Tree>,
}


impl Scene {
    pub fn new(gpu: &'static Gpu, find: Find) -> Result<Scene, String> {
        if !gpu.caps.rays {
            return Err("the graphics card or its driver has no ray tracing".into());
        }
        Ok(Scene {
            gpu,
            find,
            place: program(gpu, include_bytes!("../shaders/place.comp.spv"))?,
            uploads: Uploads::new(gpu),
            models: vec![None], // (0 is nobody's.)
            by_mesh: HashMap::new(),
            free: VecDeque::new(),
            trees: gpu.buffer(MODELS as u64 * 8)?,
            changed: vec![0],
            wanted: VecDeque::new(),
            frame: 0,
            budget: 600_000,
            entries: Vec::new(),
            standing: Vec::new(),
            moving: Vec::new(),
            scratch: None,
            places: None,
            top: None,
            moving_tree: None,
            counts: VecDeque::new(),
            idle: Vec::new(),
            counted: 0,
            old: Vec::new(),
        })
    }

    fn number(&mut self, m: &Mesh, after: u64) -> u32 {
        if let Some(&n) = self.by_mesh.get(m) {
            return n;
        }
        let model = Model { mesh: *m, tree: None, asked: None, users: 0, seen: self.frame, due: self.frame + after };
        let rested = self.free.front().is_some_and(|f| f.0 + 16 < self.frame);
        let n = match if rested { self.free.pop_front() } else { None } {
            Some((_, n)) => {
                self.models[n as usize] = Some(model);
                n
            }
            None if (self.models.len() as u32) < MODELS => {
                self.models.push(Some(model));
                self.models.len() as u32 - 1
            }
            None => return 0,
        };
        self.by_mesh.insert(*m, n);
        self.changed.push(n);
        self.wanted.push_back(n);
        n
    }
    /// A mesh that is to be kept until it is given back: its number (0: none left). `after`: so many frames from now its corners are there.
    pub fn take(&mut self, m: &Mesh, after: u64) -> u32 {
        let n = self.number(m, after);
        if let Some(x) = &mut self.models[n as usize] {
            x.users += 1;
        }
        n
    }
    pub fn give(&mut self, n: u32) {
        if let Some(x) = self.models.get_mut(n as usize).and_then(|x| x.as_mut()) {
            x.users = x.users.saturating_sub(1);
            if x.users == 0 {
                self.remove(n);
            }
        }
    }
    fn remove(&mut self, n: u32) {
        if let Some(x) = self.models[n as usize].take() {
            if let Some(q) = x.asked {
                self.gpu.forget(Query::Size, q);
            }
            self.by_mesh.remove(&x.mesh);
            self.old.extend(x.tree);
            self.free.push_back((self.frame, n));
            self.changed.push(n);
        }
    }

    /// A new frame: what the last one held is forgotten, but for what is kept.
    pub fn begin(&mut self) {
        self.frame += 1;
        self.entries.clear();
        self.standing.clear();
        self.moving.clear();
        self.old.clear();
        self.uploads.turn();
        while self.counts.front_mut().is_some_and(|c| self.gpu.passed(&mut c.0)) {
            let (_, b) = self.counts.pop_front().unwrap();
            // SAFETY: the copy into it is finished.
            self.counted = unsafe { (b.ptr() as *const u32).read_volatile() };
            self.idle.push(b);
        }
        if self.frame % 256 == 0 {
            let now = self.frame;
            let l: Vec<u32> = self.models.iter().enumerate().filter(|(_, m)| m.as_ref().is_some_and(|m| m.users == 0 && m.seen + REST < now)).map(|x| x.0 as u32).collect();
            l.into_iter().for_each(|n| self.remove(n));
        }
    }

    /// A mesh that stays as it is in its own space, put into the world by the three rows of four numbers at `rows`.
    pub fn stand(&mut self, m: &Mesh, rows: u64) {
        let n = self.number(m, 0);
        let Some(x) = &mut self.models[n as usize] else { return };
        x.seen = self.frame;
        match &x.tree {
            Some(t) => self.entries.push([t.address, rows]),
            // (Sorted in this frame, if its share allows it: before those that are only taken.)
            None => {
                self.standing.push((n, rows));
                self.wanted.push_front(n);
            }
        }
    }
    /// A mesh whose corners are this frame's alone.
    pub fn moving(&mut self, m: &Mesh, rows: u64) {
        self.moving.extend(m.triangles(self.find, rows));
    }

    /// Bytes of the trees that are kept, how many there are, and how many are still to be sorted.
    pub fn kept(&self) -> (u64, usize, usize) {
        let l = || self.models.iter().flatten().filter_map(|m| m.tree.as_ref());
        (l().map(|t| t.size).sum(), l().count(), self.wanted.len())
    }

    /// Records what makes this frame's triangles ready for rays. `more` records what puts further places there (`Room`).
    pub fn build(&mut self, c: &mut Commands, more: impl FnOnce(&mut Commands, &Room) -> Result<(), String>) -> Result<Built, String> {
        let gpu = self.gpu;
        let mut built = Built::default();
        // What is sorted to be kept: as much as this frame's share allows.
        let mut waiting: Vec<(u32, Triangles, u64)> = Vec::new();
        for _ in 0..self.wanted.len() {
            let Some(n) = self.wanted.pop_front() else { break };
            let Some(x) = self.models[n as usize].as_mut().filter(|x| x.tree.is_none()) else { continue };
            let k = x.mesh.count / 3;
            if x.due > self.frame || built.new > 0 && built.new + k > self.budget {
                self.wanted.push_back(n);
                if built.new > self.budget {
                    break;
                }
                continue;
            }
            // (Gone before its turn came: whoever took it gives it back.)
            let Some(t) = x.mesh.triangles(self.find, 0) else { continue };
            let s = gpu.size_of(&[t], Build::Keep);
            x.tree = Some(gpu.tree(s.tree, false)?);
            built.new += k;
            waiting.push((n, t, s.scratch));
        }
        for (n, rows) in self.standing.drain(..) {
            if let Some(t) = self.models[n as usize].as_ref().and_then(|x| x.tree.as_ref()) {
                self.entries.push([t.address, rows]);
            }
        }
        // What moves: one tree for all of it.
        let mut moving_scratch = 0;
        if !self.moving.is_empty() {
            built.moving = self.moving.iter().map(|t| t.triangles).sum();
            let s = gpu.size_of(&self.moving, Build::Quick);
            if self.moving_tree.as_ref().is_none_or(|t| t.size < s.tree) {
                self.moving_tree = Some(gpu.tree(s.tree + s.tree / 2, false)?);
            }
            moving_scratch = s.scratch;
            self.entries.push([self.moving_tree.as_ref().unwrap().address, 0]);
        }
        // Room for the places: those known here, then as many as the caller's program filled lately, and some more.
        let known = self.entries.len() as u32;
        let more_most = (self.counted + self.counted / 4 + 2048).next_multiple_of(1024).min(MOST);
        let count = known + more_most;
        let align = gpu.caps.scratch_align;
        if self.top.as_ref().is_none_or(|t| t.1 < count) {
            let most = (count + count / 4).next_power_of_two().max(8192);
            self.top = Some((gpu.tree(gpu.size_of_top(most).tree, true)?, most));
        }
        let (top, most) = self.top.as_ref().unwrap();
        let grown = |b: &mut Option<Buffer>, bytes: u64| -> Result<u64, String> {
            if b.as_ref().is_none_or(|b| b.size < bytes) {
                *b = Some(gpu.buffer((bytes + bytes / 4).max(1 << 20))?);
            }
            Ok(b.as_ref().unwrap().address)
        };
        // (Behind the places the word that counts them.)
        let places = grown(&mut self.places, count as u64 * 64 + 256)?;
        let counter = places + count as u64 * 64;
        let need = waiting.iter().map(|w| w.2.next_multiple_of(align)).sum::<u64>() + moving_scratch.next_multiple_of(align);
        let scratch = grown(&mut self.scratch, need.max(gpu.size_of_top(*most).scratch) + align)?.next_multiple_of(align);
        let entries = if known > 0 {
            // SAFETY: plain numbers, looked at as bytes.
            self.uploads.put(unsafe { std::slice::from_raw_parts(self.entries.as_ptr() as *const u8, self.entries.len() * 16) })?
        } else {
            0
        };
        // The last frame worked in the same memory; and what is sorted now was brought by copies and programs.
        c.buffers(Access::Work, Access::Build);
        c.buffers(Access::Work, Access::Storage);
        c.buffers(Access::Build, Access::Build);
        c.buffers(Access::Build, Access::CopyTo);
        c.buffers(Access::Work, Access::CopyTo);
        c.buffers(Access::Trace, Access::Build);
        c.barriers();
        // Trees whose size is known by now move into as little as they need. (This frame's places still name the old ones.)
        let mut moved = 0;
        for (n, x) in self.models.iter_mut().enumerate() {
            let Some(x) = x else { continue };
            let Some(q) = x.asked else { continue };
            let Some(size) = gpu.answer(Query::Size, q) else { continue };
            x.asked = None;
            if let Some(t) = x.tree.as_mut().filter(|t| size > 0 && size < t.size) {
                let to = gpu.tree(size, false)?;
                c.compact(t, &to);
                self.old.push(std::mem::replace(t, to));
                self.changed.push(n as u32);
                moved += 1;
            }
            if moved >= 64 {
                break;
            }
        }
        // (A place named by address stays good for this frame: what is known here was put down before the move, and the old one is kept that long.)
        let mut at = scratch;
        let mut builds: Vec<TreeBuild> = Vec::with_capacity(waiting.len() + 1);
        let lists: Vec<[Triangles; 1]> = waiting.iter().map(|w| [w.1]).collect();
        for ((n, _, s), l) in waiting.iter().zip(&lists) {
            let Some(to) = self.models[*n as usize].as_ref().and_then(|x| x.tree.as_ref()) else { continue };
            builds.push(TreeBuild { to, from: l, how: Build::Keep, scratch: at });
            at += s.next_multiple_of(align);
            self.changed.push(*n);
        }
        if let (true, Some(to)) = (moving_scratch > 0, &self.moving_tree) {
            builds.push(TreeBuild { to, from: &self.moving, how: Build::Quick, scratch: at });
        }
        if !builds.is_empty() {
            c.build(&builds);
        }
        drop(builds);
        // The list of trees as it is now, for the caller's program.
        self.changed.sort_unstable();
        self.changed.dedup();
        for n in self.changed.drain(..) {
            let a = self.models[n as usize].as_ref().and_then(|x| x.tree.as_ref()).map_or(0, |t| t.address);
            c.write_buffer(&self.trees, n as u64 * 8, &two(a));
        }
        // Places nobody fills are nobody's.
        let (b, first) = (self.places.as_ref().unwrap(), known as u64 * 64);
        c.fill_buffer(b, first, more_most as u64 * 64 + 16, 0);
        if moved > 0 || !waiting.is_empty() {
            c.buffers(Access::Build, Access::Build);
        }
        c.buffers(Access::CopyTo, Access::Storage);
        c.barriers();
        for w in &waiting {
            if let Some(x) = self.models[w.0 as usize].as_mut() {
                x.asked = gpu.query(Query::Size);
                if let (Some(q), Some(t)) = (x.asked, &x.tree) {
                    c.ask_size(t, q);
                }
            }
        }
        if known > 0 {
            let (a, b) = (two(entries), two(places));
            c.compute(&self.place, &[a[0], a[1], b[0], b[1], known], known.div_ceil(64), 1, 1);
        }
        more(c, &Room { places: places + first, count: counter, most: more_most, trees: self.trees.address })?;
        c.buffers(Access::Storage, Access::Build);
        c.buffers(Access::Storage, Access::CopyFrom);
        c.barriers();
        let back = match self.idle.pop() {
            Some(b) => b,
            None => gpu.readback_buffer(16)?,
        };
        c.copy_buffer(self.places.as_ref().unwrap(), count as u64 * 64, &back, 0, 4);
        c.build_top(top, places, count, scratch);
        c.buffers(Access::Build, Access::Trace);
        c.barriers();
        self.counts.push_back((gpu.point(), back));
        (built.tree, built.places) = (top.address, known + self.counted.min(more_most));
        Ok(built)
    }
}
