//! Watches a game's pictures as they are shown. Each is put on the card between the one before it and the one after it, and once more between those four before
//! and after: how every part of it moved is looked for (`moved.comp`), and what of it neither of the others shows, or both show and it lacks, is counted
//! (`judge.comp`) in a grid of cells of 32 points. The processor reads the grids and says what flashes, flickers, disappears, pops, tears or stands still
//! ([`judge`]). The last pictures stay on the card a while, so that those a fault is seen in can be kept; of all others nothing is left.
//!
//! Nothing here knows the game: it takes finished pictures, in an ordinary display's terms, HDR10's or linear light.
//!
//! The shaders' SPIR-V lies beside their source (`tools/build/programs.sh`).
//!
//! (From another port, `crates/watch`, c02d557d and its working copies of 2026-12-23, 16:40 and 23:30: ghosting (`double`) since, and `flicker`, which that
//! port has from another port; docs/PROVENANCE.md.)

pub mod judge;

use gpu::{Access, Buffer, Commands, Format, Gpu, IDENTITY, Image, ImageDesc, ImageKind, Pipeline, Region, Slots, View, ViewDesc, ViewKind, usage};

/// A cell of the grid, in points of the picture (`look.glsl`).
pub const CELL: u32 = 32;
/// Numbers the card says of each cell (`judge.comp`).
pub const EACH: usize = 33;
/// How many pictures lie between a picture and the two it is compared with.
pub const SPANS: [u64; 2] = [1, 4];
/// Pictures that stay on the card: the widest span's three, and as many as may pass until a fault in them is known.
const STAY: usize = 18;
/// As far off is no difference, and as far off is a plain one (of 1).
const NEAR: f32 = 5.0 / 255.0;
const FAR: f32 = 32.0 / 255.0;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// An image of the watch's own with its place in the table.
struct Own {
    image: Image,
    _view: View,
    slot: Slots,
}

impl Own {
    fn new(gpu: &'static Gpu, size: (u32, u32), format: Format, written: bool) -> Result<Own, String> {
        let u = usage::SAMPLED | if written { usage::STORAGE } else { 0 };
        let d = ImageDesc { kind: ImageKind::D2, format, width: size.0, height: size.1, depth: 1, layers: 1, mips: 1, samples: 1, usage: u, cube: false };
        let image = gpu.image(&d)?;
        let view = gpu.view(&image, &ViewDesc { kind: ViewKind::D2, format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: u })?;
        let slot = gpu.slots(1)?;
        gpu.put(&[(slot.first, &view, false)]);
        if written {
            gpu.put(&[(slot.first, &view, true)]);
        }
        Ok(Own { image, _view: view, slot })
    }
}

/// A picture that stays on the card.
struct Kept {
    number: u64,
    /// As it was shown; its brightness four and sixteen times smaller.
    whole: Own,
    small: [Own; 2],
    /// Where its parts were so many pictures before (`SPANS`).
    ways: [Buffer; SPANS.len()],
    /// How much of each cell moves by itself, of 64 (`take`'s `motion`).
    own: Buffer,
}

/// The card's word on one picture, there once the work it was recorded with is done.
pub struct Look {
    /// The picture, and how many lie between it and those it was compared with.
    pub number: u64,
    pub span: u64,
    pub grid: (u32, u32),
    cells: Buffer,
}

impl Look {
    /// Its cells, row by row. (Only when the work is done.)
    pub fn cells(&self) -> Vec<judge::Cell> {
        let n = self.grid.0 as usize * self.grid.1 as usize;
        // SAFETY: mapped, as large, written by the card before.
        let l = unsafe { std::slice::from_raw_parts(self.cells.ptr() as *const [u32; EACH], n) };
        l.iter().map(judge::Cell::from).collect()
    }
}

/// A picture on its way back from the card, for a file: rows of four bytes a point (eight for a window of linear light).
pub struct Copy {
    pub number: u64,
    pub size: (u32, u32),
    pub format: Format,
    pub buffer: Buffer,
}

pub struct Watch {
    gpu: &'static Gpu,
    programs: [Pipeline; 4],
    size: (u32, u32),
    format: Format,
    linear: bool,
    kept: Vec<Kept>,
    /// The steps' ways before the last, and the cells as the card counts them.
    steps: [Buffer; 2],
    cells: Buffer,
    next: usize,
    spare: Vec<Buffer>,
}

impl Watch {
    /// For pictures of this size and format; `linear`: in linear light, 80 nits the unit.
    pub fn new(gpu: &'static Gpu, size: (u32, u32), format: Format, linear: bool) -> Result<Watch, String> {
        if size.0 < 4 * CELL || size.1 < 4 * CELL {
            return Err(format!("pictures of {}x{} are too small to watch", size.0, size.1));
        }
        let program = |b: &[u8]| gpu.module(&words(b)).and_then(|m| gpu.compute(&m, 0));
        let programs = [program(include_bytes!("../shaders/smaller.comp.spv"))?, program(include_bytes!("../shaders/moved.comp.spv"))?, program(include_bytes!("../shaders/judge.comp.spv"))?, program(include_bytes!("../shaders/moving.comp.spv"))?];
        let grid = (size.0.div_ceil(CELL), size.1.div_ceil(CELL));
        let (ways, cells) = (8 * grid.0 as u64 * grid.1 as u64, 4 * EACH as u64 * grid.0 as u64 * grid.1 as u64);
        let mut kept = Vec::new();
        for _ in 0..STAY {
            let small = |by: u32| Own::new(gpu, (size.0.div_ceil(by), size.1.div_ceil(by)), Format(54), true);
            kept.push(Kept { number: 0, whole: Own::new(gpu, size, format, false)?, small: [small(4)?, small(16)?], ways: [gpu.buffer(ways)?, gpu.buffer(ways)?], own: gpu.buffer(ways / 2)? });
        }
        Ok(Watch { gpu, programs, size, format, linear, kept, steps: [gpu.buffer(ways)?, gpu.buffer(ways)?], cells: gpu.buffer(cells)?, next: 0, spare: Vec::new() })
    }

    /// Whether it was made for such pictures.
    pub fn fits(&self, size: (u32, u32), format: Format, linear: bool) -> bool {
        (self.size, self.format, self.linear) == (size, format, linear)
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    pub fn grid(&self) -> (u32, u32) {
        (self.size.0.div_ceil(CELL), self.size.1.div_ceil(CELL))
    }

    /// Bytes of the card's memory it holds.
    pub fn bytes(&self) -> u64 {
        let ways: u64 = self.steps.iter().map(|b| b.size).sum::<u64>() + self.cells.size;
        self.kept.iter().map(|k| k.whole.image.bytes() + k.small.iter().map(|s| s.image.bytes()).sum::<u64>() + k.ways.iter().map(|b| b.size).sum::<u64>() + k.own.size).sum::<u64>() + ways
    }

    fn of(&self, number: u64) -> Option<usize> {
        self.kept.iter().position(|k| number > 0 && k.number == number)
    }

    /// Takes the picture `image` (readable for copies now) as number `number`, one more than the last (from 1 on), and records what there is to say of the
    /// pictures before it that it completes.
    /// `motion`: the engine's own picture of how far each point went since the frame before, as a share of the picture (its place in the card's table; readable now).
    pub fn take(&mut self, c: &mut Commands, image: &Image, number: u64, motion: Option<u32>) -> Result<Vec<Look>, String> {
        let i = self.next;
        self.next = (i + 1) % STAY;
        c.label("the watch");
        let (size, grid) = (self.size, self.grid());
        let all = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] };
        let k = &mut self.kept[i];
        k.number = number;
        c.image(&k.whole.image, Access::Nothing, Access::CopyTo);
        c.barriers();
        c.copy_image(image, &all, &k.whole.image, &all);
        c.image(&k.whole.image, Access::CopyTo, Access::Read);
        let mut from = k.whole.slot.first;
        for (step, s) in k.small.iter().enumerate() {
            c.image(&s.image, Access::Nothing, Access::Storage);
            c.barriers();
            let (w, h) = (s.image.desc.width, s.image.desc.height);
            c.compute(&self.programs[0], &[w, h, from, s.slot.first, (step == 0) as u32, self.linear as u32], w.div_ceil(8), h.div_ceil(8), 1);
            c.image(&s.image, Access::Storage, Access::Read);
            from = s.slot.first;
        }
        let two = |b: &Buffer| [b.address as u32, (b.address >> 32) as u32];
        match motion {
            Some(m) => {
                let [a, b] = two(&k.own);
                c.compute(&self.programs[3], &[a, b, size.0, size.1, grid.0, grid.1, m], grid.0.div_ceil(8), grid.1.div_ceil(8), 1);
            }
            None => {
                c.fill_buffer(&k.own, 0, 4 * grid.0 as u64 * grid.1 as u64, 0);
                c.buffers(Access::CopyTo, Access::Compute);
            }
        }
        let coarse = (grid.0.div_ceil(2), grid.1.div_ceil(2));
        let mut looks = Vec::new();
        for (at, span) in SPANS.into_iter().enumerate() {
            let Some(m) = number.checked_sub(span).and_then(|n| self.of(n)) else { continue };
            let (now, then) = (&self.kept[i], &self.kept[m]);
            // (Sixteen times smaller, four times, as it is: each step looks around what the one before found. Then by the pattern alone.)
            let steps = [
                (&self.steps[1], &self.steps[0], coarse, coarse, 0),
                (&self.steps[0], &self.steps[1], grid, coarse, 1),
                (&self.steps[1], &self.steps[0], grid, grid, 2),
                (&self.steps[0], &now.ways[at], grid, grid, 3),
            ];
            for (before, to, n, old, what) in steps {
                c.buffers(Access::Compute, Access::Compute);
                c.barriers();
                let place = |k: &Kept| if what >= 2 { k.whole.slot.first } else { k.small[1 - what as usize].slot.first };
                let [a, b] = [two(before), two(to)];
                c.compute(&self.programs[1], &[a[0], a[1], b[0], b[1], n.0, n.1, old.0, old.1, place(now), place(then), what, self.linear as u32], n.0, n.1, 1);
            }
            let Some(f) = number.checked_sub(2 * span).and_then(|n| self.of(n)) else { continue };
            let bytes = 4 * EACH as u64 * grid.0 as u64 * grid.1 as u64;
            let back = match self.spare.pop() {
                Some(b) => b,
                None => self.gpu.readback_buffer(bytes)?,
            };
            c.buffers(Access::Compute, Access::CopyTo);
            c.barriers();
            c.fill_buffer(&self.cells, 0, bytes, 0);
            c.buffers(Access::CopyTo, Access::Compute);
            c.barriers();
            let [l, e, o] = [two(&now.ways[at]), two(&then.ways[at]), two(&self.cells)];
            let mut w = vec![l[0], l[1], e[0], e[1], o[0], o[1], size.0, size.1, grid.0, grid.1];
            w.extend([self.kept[f].whole.slot.first, then.whole.slot.first, now.whole.slot.first, self.linear as u32, NEAR.to_bits(), FAR.to_bits()]);
            w.extend(two(&then.own));
            c.compute(&self.programs[2], &w, size.0.div_ceil(8), size.1.div_ceil(8), 1);
            c.buffers(Access::Compute, Access::CopyFrom);
            c.barriers();
            c.copy_buffer(&self.cells, 0, &back, 0, bytes);
            c.buffers(Access::CopyTo, Access::Compute);
            looks.push(Look { number: number - span, span, grid, cells: back });
        }
        c.barriers();
        c.label_end();
        Ok(looks)
    }

    /// The buffer of a look that was read, for another.
    pub fn read(&mut self, l: Look) {
        if self.spare.len() < 32 && l.grid == self.grid() {
            self.spare.push(l.cells);
        }
    }

    /// Whether the picture is still on the card.
    pub fn has(&self, number: u64) -> bool {
        self.of(number).is_some()
    }

    /// Records the copy of a picture that is still there, for a file.
    pub fn keep(&self, c: &mut Commands, number: u64) -> Result<Option<Copy>, String> {
        let Some(i) = self.of(number) else { return Ok(None) };
        let wide = if self.format == Format::RGBA16F { 8 } else { 4 };
        let buffer = self.gpu.readback_buffer(self.size.0 as u64 * self.size.1 as u64 * wide)?;
        let image = &self.kept[i].whole.image;
        c.image(image, Access::Read, Access::CopyFrom);
        c.barriers();
        c.copy_from_image(image, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [self.size.0, self.size.1, 1] }, &buffer, 0, false);
        c.image(image, Access::CopyFrom, Access::Read);
        c.barriers();
        Ok(Some(Copy { number, size: self.size, format: self.format, buffer }))
    }
}
