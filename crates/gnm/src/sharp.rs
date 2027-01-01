//! The console's descriptions taken apart: T# (texture), S# (sampler), targets; and its formats as ours.

use gpu::{Compare, Filter, Format, SamplerDesc, Wrap};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    D1,
    D2,
    D3,
    Cube,
    D1Array,
    D2Array,
}

/// A T#, 8 words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Texture {
    pub address: u64,
    pub data: u8,
    pub number: u8,
    pub kind: Kind,
    pub width: u32,
    pub height: u32,
    /// Slices of a deep texture, else all layers the memory holds.
    pub depth: u32,
    pub pitch: u32,
    /// Which channel each component reads: 0, 1 (the numbers), 4 to 7 (red to alpha).
    pub order: [u8; 4],
    pub first_mip: u32,
    pub last_mip: u32,
    pub tiling: u8,
    /// Sizes of the smaller levels are padded to powers of two.
    pub padded: bool,
    pub first_layer: u32,
    pub last_layer: u32,
}

impl Texture {
    pub fn read(w: &[u32; 8]) -> Texture {
        Texture {
            address: ((w[0] as u64) | ((w[1] & 0xFF) as u64) << 32) << 8 & ((1 << 40) - 1),
            data: (w[1] >> 20 & 0x3F) as u8,
            number: (w[1] >> 26 & 0xF) as u8,
            kind: match w[3] >> 28 {
                8 => Kind::D1,
                10 => Kind::D3,
                11 => Kind::Cube,
                12 => Kind::D1Array,
                13 | 15 => Kind::D2Array,
                _ => Kind::D2,
            },
            width: (w[2] & 0x3FFF) + 1,
            height: (w[2] >> 14 & 0x3FFF) + 1,
            depth: (w[4] & 0x1FFF) + 1,
            pitch: (w[4] >> 13 & 0x3FFF) + 1,
            order: std::array::from_fn(|i| (w[3] >> (3 * i) & 7) as u8),
            first_mip: w[3] >> 12 & 0xF,
            last_mip: w[3] >> 16 & 0xF,
            tiling: (w[3] >> 20 & 0x1F) as u8,
            padded: w[3] >> 25 & 1 != 0,
            first_layer: w[5] & 0x1FFF,
            last_layer: w[5] >> 13 & 0x1FFF,
        }
    }
    pub fn format(&self) -> Option<Format> {
        format(self.data, self.number)
    }
    /// Our numbers for `order`: 0 to 3 the channels, 4 zero, 5 one.
    pub fn swizzle(&self) -> [u8; 4] {
        self.order.map(|o| match o {
            0 => 4,
            1 => 5,
            o => o & 3,
        })
    }
}

/// A data format and a kind of number as one of our formats (DXGI's numbers).
#[rustfmt::skip]
pub fn format(data: u8, number: u8) -> Option<Format> {
    Some(Format(match (data, number) {
        (1, 0 | 9) => 61, (1, 1) => 63, (1, 4) => 62, (1, 5) => 64,
        (2, 0) => 56, (2, 1) => 58, (2, 4) => 57, (2, 5) => 59, (2, 7) => 54,
        (3, 0 | 9) => 49, (3, 1) => 51, (3, 4) => 50, (3, 5) => 52,
        (4, 4) => 42, (4, 5) => 43, (4, 7) => 41,
        (5, 0) => 35, (5, 1) => 37, (5, 4) => 36, (5, 5) => 38, (5, 7) => 34,
        (6 | 7, 7) => 26,
        (9, 0) => 24, (9, 4) => 25,
        (10, 0) => 28, (10, 1) => 31, (10, 4) => 30, (10, 5) => 32, (10, 9) => 29,
        (11, 4) => 17, (11, 5) => 18, (11, 7) => 16,
        (12, 0) => 11, (12, 1) => 13, (12, 4) => 12, (12, 5) => 14, (12, 7) => 10,
        (14, 4) => 3, (14, 5) => 4, (14, 7) => 2,
        (34, 7) => 67,
        (35, 9) => 72, (35, _) => 71, (36, 9) => 75, (36, _) => 74, (37, 9) => 78, (37, _) => 77,
        (38, 1) => 81, (38, _) => 80, (39, 1) => 84, (39, _) => 83,
        (40, 1) => 96, (40, _) => 95, (41, 9) => 99, (41, _) => 98,
        _ => return None,
    }))
}

/// Bytes of a texel, or of a block of 4 x 4, and the block's side.
pub fn texel(data: u8) -> (u32, u32) {
    match data {
        1 => (1, 1),
        2 | 3 | 16..=19 => (2, 1),
        11 | 12 => (8, 1),
        14 => (16, 1),
        35 | 38 => (8, 4),
        36 | 37 | 39..=41 => (16, 4),
        _ => (4, 1),
    }
}

/// An S# as our sampler.
///
/// The console compares in the lookups that ask for it, whatever the S# says: nine of the engine's fifteen name "always" and are only ever used without (`shaders` example `compares`). A PC's card may go by the
/// sampler instead: NVIDIA's before the GTX 16 then give 1 for every lookup of a depth or a single float, and until 2027-01-02 all that stands was taken for hidden there, the sword's light for buried (issue 15).
pub fn sampler(w: &[u32; 4]) -> SamplerDesc {
    let wrap = |v: u32| match v & 7 {
        0 => Wrap::Repeat,
        1 => Wrap::Mirror,
        2 => Wrap::Clamp,
        3 | 5 | 7 => Wrap::MirrorOnce,
        _ => Wrap::Border,
    };
    // Filters: bit 0 bilinear, bit 1 anisotropic.
    let linear = |v: u32| if v & 1 != 0 { Filter::Linear } else { Filter::Nearest };
    let ratio = 1u8 << (w[0] >> 9 & 7).min(4);
    let min = w[2] >> 22 & 3;
    let compare = w[0] >> 12 & 7;
    let bias = ((w[2] & 0x3FFF) as i32) << 18 >> 18;
    let border: [f32; 4] = match w[3] >> 30 {
        1 => [0.0, 0.0, 0.0, 1.0],
        2 => [1.0; 4],
        _ => [0.0; 4],
    };
    SamplerDesc {
        min: linear(min),
        mag: linear(w[2] >> 20 & 3),
        // (Z and mip filter: 0 none, 1 nearest, 2 linear.)
        mip: if w[2] >> 26 & 3 == 2 { Filter::Linear } else { Filter::Nearest },
        wrap: [wrap(w[0]), wrap(w[0] >> 3), wrap(w[0] >> 6)],
        anisotropy: if min & 2 != 0 { ratio } else { 1 },
        // (Not where depths are compared, nor for textures without levels.)
        finer: compare == 0 && w[2] >> 26 & 3 != 0 && min & 1 != 0 && w[2] >> 20 & 1 != 0,
        compare: (compare != 0 && compare != 7).then(|| Compare::from_index(compare)),
        bias: (bias as f32 / 256.0).to_bits(),
        min_lod: ((w[1] & 0xFFF) as f32 / 256.0).to_bits(),
        max_lod: ((w[1] >> 12 & 0xFFF) as f32 / 256.0).to_bits(),
        border: border.map(f32::to_bits),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine's for the occluders' depth and the soft edges of particles, and the two its shadows are looked up with.
    #[test]
    fn only_what_compares_is_a_sampler_that_compares() {
        let of = |a: u32, c: u32| sampler(&[a, 0xFF_F000, c, 0x4000_0000]);
        assert_eq!([of(0x0800_7092, 0x0500_0000).compare, of(0x0800_7000, 0x0500_0000).compare, of(0x0806_0600, 0x0AF0_0000).compare], [None; 3]);
        assert_eq!([of(0x0800_4092, 0x0500_0000).compare, of(0x0800_4092, 0x0650_0000).compare], [Some(Compare::Greater); 2]);
        assert_eq!((of(0x0800_7092, 0x0500_0000).wrap, of(0x0800_7092, 0x0500_0000).min), ([Wrap::Clamp; 3], Filter::Nearest));
    }

    #[test]
    fn reads_a_texture() {
        // 1024 x 512, BC1 sRGB, 11 levels, the first one at level 2, thin tiles.
        let w = [0x10_5F2E_00, 35 << 20 | 9 << 26, 1023 | 511 << 14, 0xFAC | 2 << 12 | 10 << 16 | 13 << 20 | 13 << 28, 1023 << 13, 0, 0, 0];
        let t = Texture::read(&w);
        assert_eq!((t.width, t.height, t.first_mip, t.last_mip, t.tiling, t.kind), (1024, 512, 2, 10, 13, Kind::D2Array));
        assert_eq!((t.format(), t.swizzle()), (Some(Format(72)), [0, 1, 2, 3]));
    }
}
