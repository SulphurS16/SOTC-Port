//! Occlusion and shadows by rays, from the triangles an engine draws anyway.
//!
//! * `Scene` keeps them sorted for rays (trees, `gpu::Tree`): a mesh once, however often it stands somewhere, placed each frame by the engine's own rows of
//!   numbers; what moves within itself (skin, cloth) sorted anew for each frame. All of it on the device: the engine's corners, indices and rows are read where
//!   they lie, by address.
//! * `Light` sends the rays, puts successive frames together, evens out what is left and puts the result into images of the engine's.
//!
//! What is drawn, what belongs together, how a frame is seen and where the results go is the caller's to say; nothing here knows an engine.
//!
//! (From another port, its `crates/rays`, 2026-12-24, whose rays, filters and way of putting frames together these are: docs/PROVENANCE.md.)

mod light;
mod scene;

pub use light::{CAMERA, Kind, Light, Times, To, Want};
pub use scene::{Built, Find, Mesh, Room, Scene};

fn program(gpu: &'static gpu::Gpu, b: &[u8]) -> Result<gpu::Pipeline, String> {
    let words: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    gpu.compute(&gpu.module(&words)?, 0)
}
/// An address as two words.
pub fn two(a: u64) -> [u32; 2] {
    [a as u32, (a >> 32) as u32]
}

/// Memory the processor writes for one frame and the pictures between it and the next; taken again once the device is past all of them.
struct Uploads {
    gpu: &'static gpu::Gpu,
    made: Vec<(Used, gpu::Buffer)>,
}
enum Used {
    Free,
    /// By this frame.
    Now,
    /// By one before: until then.
    Until(gpu::Point),
}
impl Uploads {
    fn new(gpu: &'static gpu::Gpu) -> Uploads {
        Uploads { gpu, made: Vec::new() }
    }
    /// A new frame: nothing recorded from now on uses what the last one put here.
    fn turn(&mut self) {
        for (u, _) in &mut self.made {
            match u {
                Used::Now => *u = Used::Until(self.gpu.point()),
                Used::Until(p) => {
                    if self.gpu.passed(p) {
                        *u = Used::Free;
                    }
                }
                Used::Free => {}
            }
        }
    }
    /// The bytes, where programs find them (at a multiple of 256).
    fn put(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let need = bytes.len() as u64 + 256;
        let i = match self.made.iter().position(|b| matches!(b.0, Used::Free) && b.1.size >= need) {
            Some(i) => i,
            None => {
                self.made.retain(|b| !matches!(b.0, Used::Free) || b.1.size >= need);
                self.made.push((Used::Free, self.gpu.upload_buffer(need.next_power_of_two().max(65536))?));
                self.made.len() - 1
            }
        };
        let (used, b) = &mut self.made[i];
        *used = Used::Now;
        let at = b.address.next_multiple_of(256) - b.address;
        // SAFETY: nobody else writes it, and it has room for as much.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.ptr().add(at as usize), bytes.len()) };
        Ok(b.address + at)
    }
    fn words(&mut self, w: &[u32]) -> Result<u64, String> {
        // SAFETY: plain numbers, looked at as bytes.
        self.put(unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) })
    }
}
