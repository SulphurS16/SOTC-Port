//! The port's own programs for the card (`programs/*.comp`, compiled by tools/build/programs.sh).

use gnm::gpu::Pipeline;
use std::sync::OnceLock;

pub struct Own {
    name: &'static str,
    spirv: &'static [u8],
    made: OnceLock<Option<Pipeline>>,
}

impl Own {
    const fn new(name: &'static str, spirv: &'static [u8]) -> Own {
        Own { name, spirv, made: OnceLock::new() }
    }
    /// Made when first asked for; `ready` does that for all of them at the start.
    pub fn pipeline(&self) -> Option<&Pipeline> {
        self.made
            .get_or_init(|| {
                let words: Vec<u32> = self.spirv.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
                let g = super::core().g;
                g.module(&words).and_then(|m| g.compute(&m, 0)).map_err(|e| crate::error!("native: our program {}: {e}", self.name)).ok()
            })
            .as_ref()
    }
}

/// A bit for each thing -> arguments of one indexed draw each: the bits' and the draws' addresses, how many, indices, first
/// index. 64 things a group.
pub static VISIBLE: Own = Own::new("visible", include_bytes!("programs/visible.spv"));

/// The same for all the sections of the decals one job culled, from a table, in one dispatch.
pub static VISIBLES: Own = Own::new("visibles", include_bytes!("programs/visibles.spv"));

/// One section of the static world in one pass: what can be seen of it -> draws at the end of their buckets' lists.
pub static GATHER: Own = Own::new("gather", include_bytes!("programs/gather.spv"));

/// All the sections of the static world one job culled, in their views, from a table -> draws at the end of their buckets'
/// lists: `GATHER` for all of them in one dispatch.
pub static GATHERS: Own = Own::new("gathers", include_bytes!("programs/gathers.spv"));

/// One pass's templates of the static world's buckets -> the lists the card makes its commands from (`gnm::generated`): one
/// group of buckets alike but for their programs a work group.
pub static COMPACT: Own = Own::new("compact", include_bytes!("programs/compact.spv"));

pub fn ready() {
    for p in [&VISIBLE, &VISIBLES, &GATHER, &GATHERS, &COMPACT] {
        p.pipeline();
    }
}

/// The card's own address of one of the game's, as our programs take it: two words.
pub fn address(a: u64) -> Option<[u32; 2]> {
    let (b, at) = super::core().space.find(a)?;
    let x = b.address + at;
    Some([x as u32, (x >> 32) as u32])
}
