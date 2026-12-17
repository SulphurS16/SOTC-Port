//! A shader program of the game's files taken apart: the machine code, the registers Sony's compiler set for its stage, where
//! its user registers come from, and what it takes and gives. A file can hold several programs (a material's vertex and pixel
//! program lie in one).
//!
//! A program: `Shdr` (16 bytes: the stage's number at +8, the words of the stage's header at +9); that header (two common
//! words, the stage's registers, counts, then the slots and the semantics); the code; the slots again and `OrbShdr` (28 bytes);
//! the constants embedded in the program. Worked out on another port (its `shaders/program.rs`), checked on and
//! extended by this game's 28,184 programs: several programs in a file, the kind of slot this game uses (one pointer to a table
//! of resources), the bits for inputs that arrive raw per corner.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    Vertex,
    Pixel,
    Compute,
}

/// How a slot's descriptor, or a table of them, arrives in the user registers (Sony's numbering).
pub mod usage {
    pub const RESOURCE: u8 = 0x00;
    pub const SAMPLER: u8 = 0x01;
    pub const CONSTANTS: u8 = 0x02;
    pub const RW_RESOURCE: u8 = 0x04;
    /// The few words the caller gives, mostly one pointer to a table of resources ("SRT").
    pub const TABLE_OF_RESOURCES: u8 = 0x0A;
    pub const FETCH_SHADER: u8 = 0x12;
    pub const RESOURCE_TABLE: u8 = 0x13;
    pub const SAMPLER_TABLE: u8 = 0x15;
    pub const CONSTANT_TABLE: u8 = 0x16;
    pub const VERTEX_TABLE: u8 = 0x17;
    pub const RW_TABLE: u8 = 0x19;
    pub const GLOBAL_TABLE: u8 = 0x1A;
    pub const EXTENDED: u8 = 0x1B;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub kind: u8,
    pub slot: u8,
    /// User register, or 16 + the word of the extended user data.
    pub register: u8,
    /// Bits: register count and others, as in the file.
    pub flags: u8,
}

/// A vertex input: where a fetch leaves it (this game's programs fetch for themselves: none).
#[derive(Clone, Copy, Debug)]
pub struct VertexInput {
    pub semantic: u8,
    pub vgpr: u8,
    pub components: u8,
}

/// A value handed from the vertex to the pixel program. Both name it by its semantic: that is its location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parameter {
    pub semantic: u8,
    /// Vertex programs: the parameter's number in the code. Pixel programs: the attribute's.
    pub index: u8,
    pub flat: bool,
    pub linear: bool,
    /// Pixel inputs read raw at each of the triangle's corners.
    pub custom: bool,
    /// Pixel inputs nothing feeds: 0 (0,0,0,0), 1 (0,0,0,1), 2 (1,1,1,0), 3 (1,1,1,1).
    pub default: u8,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub stage: Stage,
    pub code: Vec<u32>,
    /// The stage's registers as in the file's header, after the two common words.
    /// Vertex: PGM_LO, PGM_HI, RSRC1, RSRC2, SPI_VS_OUT_CONFIG, SPI_SHADER_POS_FORMAT, PA_CL_VS_OUT_CNTL.
    /// Pixel: PGM_LO, PGM_HI, RSRC1, RSRC2, SPI_SHADER_Z_FORMAT, SPI_SHADER_COL_FORMAT, SPI_PS_INPUT_ENA, SPI_PS_INPUT_ADDR,
    /// SPI_PS_IN_CONTROL, SPI_BARYC_CNTL, DB_SHADER_CONTROL, CB_SHADER_MASK.
    /// Compute: PGM_LO, PGM_HI, RSRC1, RSRC2, COMPUTE_NUM_THREAD_X, Y, Z.
    pub registers: Vec<u32>,
    pub usage: Vec<Usage>,
    /// Constants compiled into the program, behind its code.
    pub embedded: Vec<u32>,
    /// The program as it lies in memory, code and constants: programs find their constants by the distance from their code.
    pub image: Vec<u32>,
    pub vertex_inputs: Vec<VertexInput>,
    pub exports: Vec<Parameter>,
    pub pixel_inputs: Vec<Parameter>,
    /// Where in the file the program's `Shdr` stands.
    pub at: usize,
}

fn u16_at(d: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(d.get(o..o + 2)?.try_into().ok()?))
}
fn find(d: &[u8], what: &[u8], from: usize) -> Option<usize> {
    d.get(from..)?.windows(what.len()).position(|w| w == what).map(|p| p + from)
}
fn words(d: &[u8]) -> Vec<u32> {
    d.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Program {
    /// Every program of a file, in order; those of stages the game doesn't draw with come as errors.
    pub fn all(d: &[u8]) -> Vec<Result<Program, String>> {
        (0..d.len().saturating_sub(16)).filter(|&i| &d[i..i + 4] == b"Shdr" && (i < 3 || &d[i - 3..i] != b"Orb")).map(|s| Self::read(d, s).unwrap_or_else(|| Err("cut short".into()))).collect()
    }

    /// The program whose header begins at `s`.
    fn read(d: &[u8], s: usize) -> Option<Result<Program, String>> {
        let header = s + 16;
        let n = d[s + 9] as usize;
        let start = header + n * 4;
        let first = find(d, b"OrbShdr", start)?;
        let embedded_bytes = u16_at(d, s + 20)? as usize * 16;
        let h = words(d.get(header..start)?);
        let slots = (h[0] >> 24) as usize;
        let hb = d.get(header..start)?;
        // By stage: the byte of the header with the number of inputs (the number of outputs follows it).
        let (stage, counts) = match d[s + 8] {
            1 => (Stage::Vertex, 36),
            2 => (Stage::Pixel, 56),
            4 => (Stage::Compute, 0),
            t => return Some(Err(format!("a program of stage {t}"))),
        };
        // The slots, repeated after the code; in the header the semantics follow them.
        let chunk = d[first + 12] as usize * 4;
        let table = first.checked_sub(chunk + slots * 4)?;
        let usage: Vec<Usage> = (0..slots).map(|i| &d[table + i * 4..table + i * 4 + 4]).map(|b| Usage { kind: b[0], slot: b[1], register: b[2], flags: b[3] }).collect();
        // (The code ends where its size says: behind it lie padding and the slots.)
        let size = ((h[0] & 0x7f_ffff) as usize).min(table.checked_sub(start)?);
        let code = words(d.get(start..start + size)?);
        let mut o = if slots == 0 { counts + 4 } else { find(hb, &d[table..table + slots * 4], 8)? + slots * 4 };
        let (mut vertex_inputs, mut exports, mut pixel_inputs) = (vec![], vec![], vec![]);
        match stage {
            Stage::Vertex => {
                for _ in 0..*hb.get(counts)? {
                    let b = hb.get(o..o + 4)?;
                    vertex_inputs.push(VertexInput { semantic: b[0], vgpr: b[1], components: b[2] });
                    o += 4;
                }
                for _ in 0..*hb.get(counts + 1)? {
                    let v = u16_at(hb, o)?;
                    exports.push(Parameter { semantic: v as u8, index: (v >> 8) as u8 & 31, flat: false, linear: false, custom: false, default: 0 });
                    o += 2;
                }
            }
            Stage::Pixel => {
                for i in 0..*hb.get(counts)? {
                    let v = u16_at(hb, o)?;
                    pixel_inputs.push(Parameter { semantic: v as u8, index: i, default: (v >> 8) as u8 & 3, flat: v & 0x400 != 0, linear: v & 0x800 != 0, custom: v & 0x1000 != 0 });
                    o += 2;
                }
            }
            Stage::Compute => {}
        }
        let embedded = words(d.get(first + 28..first + 28 + embedded_bytes).unwrap_or(&[]));
        let image = words(d.get(start..(first + 28 + embedded_bytes).min(d.len()))?);
        Some(Ok(Program { stage, code, registers: h[2..].to_vec(), usage, embedded, image, vertex_inputs, exports, pixel_inputs, at: s }))
    }

    pub fn rsrc2(&self) -> u32 {
        self.registers.get(3).copied().unwrap_or(0)
    }
    /// Scalar registers the caller fills.
    pub fn user_registers(&self) -> u16 {
        (self.rsrc2() >> 1 & 0x1F) as u16
    }
    /// Vertex programs: the user register a draw's first instance arrives in.
    pub fn instance_register(&self) -> Option<u8> {
        let r = self.registers.get(7).map_or(0, |r| r >> 28);
        (self.stage == Stage::Vertex && r != 0).then_some(r as u8)
    }
    /// The lanes of a compute group by dimension.
    pub fn threads(&self) -> [u32; 3] {
        std::array::from_fn(|i| self.registers.get(4 + i).map_or(1, |r| (r & 0xFFFF).max(1)))
    }
}

/// A program's name for the tools and the logs (`examples/look`): a hash of its code.
pub fn hash(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325, |h, w| w.to_le_bytes().iter().fold(h, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3)))
}
