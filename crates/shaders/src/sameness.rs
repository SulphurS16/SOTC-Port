//! What a program does, as numbers that depend neither on its registers nor on the order of its instructions.
//!
//! The game's materials bring a program of their own for every pass, also for those that draw depth alone, where nearly all of them do the same: fetch a
//! position, move it by the thing's matrix and the camera's. A change of pipeline costs the card more than such a draw. So each program is worked through
//! with numbers in place of values: a register holds a number made from the operation and the numbers it was made from, and what the program exports ends up
//! as one number. Programs whose numbers are the same do the same with the same tables, whatever their code looks like.
//!
//! Only programs without branches; what isn't understood for certain is an error, and the program stands for itself.

use crate::program::{Program, Stage};
use gcn::{Enc, Inst, OP_VGPR0};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// What a program does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Does {
    /// Vertex: the position.
    pub position: u64,
    /// The instructions the position comes of, by their place in the code (bytes); none where a program has leaps.
    pub needs: Vec<u32>,
    /// Vertex: what it hands on, by the semantic it goes under; pixel: which of them it takes.
    pub hands: BTreeMap<u8, u64>,
    /// All it puts out, with what decides whether a pixel is dropped.
    pub all: u64,
    /// Pixel: it drops pixels, puts out a colour or a depth, or writes memory.
    pub kills: bool,
    pub exports: bool,
    pub writes: bool,
}

impl Does {
    /// A pixel program that changes nothing: no pixel dropped, nothing put out or written.
    pub fn idle(&self) -> bool {
        !(self.kills || self.exports || self.writes)
    }
    /// The position and what a pixel program takes of the rest.
    pub fn with(&self, pixel: &Does) -> u64 {
        let mut h = self.position;
        for s in pixel.hands.keys() {
            h = mix(&[h, *s as u64, self.hands.get(s).copied().unwrap_or(0)]);
        }
        h
    }
}

fn mix(w: &[u64]) -> u64 {
    w.iter().fold(0x51_7C_C1_B7_27_22_0A_95u64, |h, w| {
        let h = (h ^ w).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        h ^ h >> 32
    })
}

/// Kinds of numbers, so that none is taken for another.
const CONST: u64 = 1;
const REGISTER: u64 = 2;
const LANE: u64 = 3;
const LOAD: u64 = 4;
const BUFFER: u64 = 5;
const FETCH: u64 = 6;
const SCALAR: u64 = 7;
const VECTOR: u64 = 8;
const COMPARE: u64 = 9;
const PART: u64 = 10;
const INPUT: u64 = 11;
const IMAGE: u64 = 12;
const EXPORT: u64 = 13;

struct State {
    /// What each number was made of, and by the instruction at which place.
    made: HashMap<u64, (u32, Vec<u64>)>,
    again: HashMap<u64, Vec<u32>>,
    moves: HashMap<u64, Vec<u32>>,
    at: u32,
    s: [u64; 128],
    scc: u64,
    v: [u64; 256],
    /// Whether every lane that began is still at work: else a result is a mixture with what the register held.
    whole: bool,
    images: Vec<(u32, crate::emit::ImageUse)>,
    out: Does,
}

type R<T> = Result<T, String>;

fn number(bits: u32) -> u64 {
    mix(&[CONST, bits as u64])
}

impl State {
    /// `mix`, and noted what it was made of.
    fn make(&mut self, w: &[u64]) -> u64 {
        let x = mix(w);
        self.made.entry(x).or_insert_with(|| (self.at, w.to_vec()));
        let l = self.again.entry(x).or_default();
        if l.last() != Some(&self.at) {
            l.push(self.at);
        }
        x
    }
    /// A value moved as it is keeps its number; who needs it needs the move as well.
    fn moved(&mut self, x: u64) -> u64 {
        let at = self.at;
        self.moves.entry(x).or_default().push(at);
        x
    }
    /// The places of all instructions a number comes of.
    fn needs(&self, x: u64) -> Vec<u32> {
        let (mut next, mut seen, mut out) = (vec![x], BTreeSet::new(), BTreeSet::new());
        while let Some(x) = next.pop() {
            if !seen.insert(x) {
                continue;
            }
            out.extend(self.moves.get(&x).into_iter().flatten());
            if let Some((_, w)) = self.made.get(&x) {
                next.extend(w);
            }
            // (Made twice by two instructions: both, one of them may be what a register holds.)
            out.extend(self.again.get(&x).into_iter().flatten());
        }
        out.into_iter().collect()
    }
    /// A 32-bit operand.
    fn get(&self, i: &Inst, op: u16) -> R<u64> {
        Ok(match op {
            0..=107 | 124 | 126 | 127 => self.s[op as usize],
            128 => number(0),
            129..=192 => number(op as u32 - 128),
            193..=208 => number((192i32 - op as i32) as u32),
            240..=247 => number([0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0][op as usize - 240].to_bits()),
            253 => self.scc,
            255 => number(i.lit.ok_or("a literal that isn't there")?),
            256.. => self.v[(op - OP_VGPR0) as usize],
            _ => return Err(format!("operand {op}")),
        })
    }
    /// A 64-bit one, as one number.
    fn pair(&mut self, i: &Inst, op: u16) -> R<u64> {
        Ok(match op {
            0..=106 | 126 => self.make(&[PART, self.s[op as usize], self.s[op as usize + 1]]),
            128..=208 | 240..=247 | 255 => mix(&[PART, self.get(i, op)?, 64]),
            _ => return Err(format!("operand {op} of 64 bits")),
        })
    }
    fn set(&mut self, r: u16, x: u64) -> R<()> {
        if r as usize >= self.s.len() {
            return Err(format!("scalar register {r}"));
        }
        self.s[r as usize] = x;
        Ok(())
    }
    fn set_pair(&mut self, r: u16, x: u64) -> R<()> {
        let (a, b) = (self.make(&[PART, x, 0]), self.make(&[PART, x, 1]));
        self.set(r, a)?;
        self.set(r + 1, b)
    }
    fn exec(&mut self) -> u64 {
        self.make(&[self.s[126], self.s[127]])
    }
    /// A vector register written in the lanes at work.
    fn put(&mut self, r: u16, x: u64) -> R<()> {
        let r = r as usize;
        if r >= self.v.len() {
            return Err(format!("vector register {r}"));
        }
        self.v[r] = if self.whole {
            x
        } else {
            let e = self.exec();
            self.make(&[LANE, x, e, self.v[r]])
        };
        Ok(())
    }

    fn scalar(&mut self, i: &Inst) -> R<()> {
        let wide = gcn::sop_is_64(i.enc, i.op);
        let (enc, op) = (i.enc as u64, i.op as u64);
        match i.enc {
            Enc::Sop1 => {
                let src = |s: &mut Self, wide| if wide { s.pair(i, i.ssrc0()) } else { s.get(i, i.ssrc0()) };
                match i.op {
                    3 => {
                        let x = src(self, false)?;
                        let x = self.moved(x);
                        self.set(i.sdst(), x)
                    }
                    4 => {
                        // (A pair moved as it is.)
                        let (d, s) = (i.sdst(), i.ssrc0());
                        if s <= 126 && s != 107 {
                            let (a, b) = (self.s[s as usize], self.s[s as usize + 1]);
                            let (a, b) = (self.moved(a), self.moved(b));
                            self.set(d, a)?;
                            self.set(d + 1, b)?;
                        } else {
                            let x = src(self, true)?;
                            self.set_pair(d, x)?;
                        }
                        self.exec_set(d);
                        Ok(())
                    }
                    // and, or, xor, andn2, orn2, nand, nor, xnor with EXEC, which is kept
                    36..=43 => {
                        let (x, e) = (src(self, true)?, self.make(&[PART, self.s[126], self.s[127]]));
                        let (lo, hi) = (self.s[126], self.s[127]);
                        self.set(i.sdst(), lo)?;
                        self.set(i.sdst() + 1, hi)?;
                        let r = self.make(&[SCALAR, enc, op, x, e]);
                        self.set_pair(126, r)?;
                        self.scc = self.make(&[r, 2]);
                        self.whole = false;
                        Ok(())
                    }
                    31..=33 | 46.. => Err(i.name()),
                    _ => {
                        let x = src(self, wide || matches!(i.op, 14 | 16 | 18 | 20 | 22))?;
                        let r = self.make(&[SCALAR, enc, op, x, self.scc * matches!(i.op, 5 | 6) as u64]);
                        if wide && !matches!(i.op, 14 | 16 | 18 | 20 | 22) { self.set_pair(i.sdst(), r)? } else { self.set(i.sdst(), r)? }
                        self.scc = self.make(&[r, 2]);
                        self.exec_set(i.sdst());
                        Ok(())
                    }
                }
            }
            Enc::Sop2 => {
                // (Shifts and fields of 64 bits take a second operand of 32.)
                let narrow = matches!(i.op, 31 | 33 | 35 | 37 | 41 | 42);
                let a = if wide { self.pair(i, i.ssrc0())? } else { self.get(i, i.ssrc0())? };
                let b = if wide && !narrow { self.pair(i, i.ssrc1())? } else { self.get(i, i.ssrc1())? };
                if i.op >= 43 {
                    return Err(i.name());
                }
                let r = self.make(&[SCALAR, enc, op, a, b, self.scc * matches!(i.op, 4 | 5 | 10 | 11) as u64]);
                if wide { self.set_pair(i.sdst(), r)? } else { self.set(i.sdst(), r)? }
                if !matches!(i.op, 10 | 11) {
                    self.scc = self.make(&[r, 2]);
                }
                self.exec_set(i.sdst());
                Ok(())
            }
            Enc::Sopc => {
                if i.op > 11 {
                    return Err(i.name());
                }
                let (a, b) = (self.get(i, i.ssrc0())?, self.get(i, i.ssrc1())?);
                self.scc = self.make(&[SCALAR, enc, op, a, b]);
                Ok(())
            }
            Enc::Sopk => {
                let d = i.sdst();
                let k = number(i.simm16() as i16 as i32 as u32);
                match i.op {
                    0 => {
                        let x = self.moved(k);
                        self.set(d, x)
                    }
                    3..=14 => {
                        let a = self.get(i, d)?;
                        self.scc = self.make(&[SCALAR, enc, op, a, k]);
                        Ok(())
                    }
                    15 | 16 => {
                        let a = self.get(i, d)?;
                        let r = self.make(&[SCALAR, enc, op, a, k]);
                        self.set(d, r)?;
                        self.scc = self.make(&[r, 2]);
                        Ok(())
                    }
                    _ => Err(i.name()),
                }
            }
            _ => Err(i.name()),
        }
    }
    fn exec_set(&mut self, d: u16) {
        if (125..=127).contains(&d) {
            self.whole = false;
        }
    }

    fn vector(&mut self, i: &Inst) -> R<()> {
        let op = i.vop3_equiv().ok_or_else(|| i.name())?;
        let long = i.enc == Enc::Vop3;
        let how = if long && !i.is_vop3b() { (i.vop3_abs() | (i.vop3_clamp() as u32) << 3 | i.vop3_omod() << 4 | i.vop3_neg() << 8) as u64 } else if long { (i.vop3_omod() << 4 | i.vop3_neg() << 8) as u64 } else { 0 };
        match op {
            0..=0xFF => {
                // (Compares of 64 bits, and classes: two of their operands aren't of 32.)
                if matches!(op >> 4 & 0xF, 2 | 3 | 6 | 7 | 0xA | 0xB | 0xE | 0xF) && op & 0xF0 >= 0x20 {
                    return Err(i.name());
                }
                let (a, b, e) = (self.get(i, i.src(0))?, self.get(i, i.src(1))?, if self.whole { 0 } else { self.exec() });
                let m = self.make(&[COMPARE, (op & !0x10) as u64, how, a, b, e]);
                self.set_pair(if long { i.vdst() } else { 106 }, m)?;
                if op >> 4 & 1 == 1 {
                    let x = self.make(&[m, 3]);
                    self.set_pair(126, x)?;
                    self.whole = false;
                }
                Ok(())
            }
            0x100..=0x13F => {
                let (a, b) = (self.get(i, i.src(0))?, self.get(i, i.src(1))?);
                let d = i.vdst();
                let mut w = vec![VECTOR, op as u64, how, a, b];
                match op {
                    // cndmask; the carries
                    0x100 | 0x128 | 0x129 | 0x12A => {
                        let x = if long { self.pair(i, i.src(2))? } else { self.pair(i, 106)? };
                        w.push(x);
                    }
                    // mac_legacy, mac
                    0x106 | 0x11F => w.push(self.v[d as usize]),
                    // madmk, madak
                    0x120 | 0x121 => w.push(number(i.lit.unwrap_or(0))),
                    // lanes read and written, compares with memory
                    0x101 | 0x102 | 0x123 | 0x124 => return Err(i.name()),
                    _ => {}
                }
                let r = self.make(&w);
                self.put(d, r)?;
                if matches!(op, 0x125..=0x12A) {
                    let e = if self.whole { 0 } else { self.exec() };
                    let x = self.make(&[r, 4, e]);
                    self.set_pair(if long { i.sdst() } else { 106 }, x)?;
                }
                Ok(())
            }
            0x140..=0x17F => {
                let two = matches!(op, 0x169..=0x16C);
                if !(two || matches!(op, 0x140..=0x15E)) || op == 0x14C {
                    return Err(i.name());
                }
                let mut w = vec![VECTOR, op as u64, how, self.get(i, i.src(0))?, self.get(i, i.src(1))?];
                if !two {
                    w.push(self.get(i, i.src(2))?);
                }
                let x = self.make(&w);
                self.put(i.vdst(), x)
            }
            0x180.. => {
                let o = op - 0x180;
                if o == 0 {
                    return Ok(());
                }
                // (Numbers of 64 bits, lanes read, registers named by a register.)
                if matches!(o, 2..=4 | 15 | 16 | 21..=26 | 47..=50 | 52 | 60..=62 | 65..=68) {
                    return Err(i.name());
                }
                let a = self.get(i, i.src(0))?;
                // (A plain move is no operation.)
                let x = if o == 1 && how == 0 {
                    self.moved(a)
                } else {
                    self.make(&[VECTOR, op as u64, how, a])
                };
                self.put(i.vdst(), x)
            }
            _ => Err(i.name()),
        }
    }

    fn run(&mut self, i: &Inst, p: &Program) -> R<()> {
        match i.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk => self.scalar(i),
            Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 => self.vector(i),
            Enc::Smrd => {
                let base = i.smrd_sbase();
                let n = match i.op {
                    0..=4 => 1 << i.op,
                    8..=12 => 1 << (i.op - 8),
                    _ => return Err(i.name()),
                };
                let off = match i.smrd_const_offset() {
                    Some(o) => (true, o as u64),
                    None => (false, self.get(i, i.smrd_offset() as u16)?),
                };
                let from = if i.op < 8 { self.make(&[LOAD, self.s[base as usize], self.s[base as usize + 1]]) } else { self.make(&[BUFFER, self.s[base as usize], self.s[base as usize + 1], self.s[base as usize + 2], self.s[base as usize + 3]]) };
                for k in 0..n {
                    let at = if off.0 { [0, off.1 + 4 * k as u64] } else { [off.1, 4 * k as u64] };
                    let x = self.make(&[from, at[0], at[1]]);
                    self.set(i.sdst() + k, x)?;
                }
                Ok(())
            }
            Enc::Mubuf | Enc::Mtbuf => {
                let load = if i.enc == Enc::Mubuf { matches!(i.op, 0..=3 | 8..=15) } else { i.op <= 3 };
                if !load || i.buf_lds() || i.buf_tfe() || i.buf_addr64() || i.buf_glc() {
                    return Err(i.name());
                }
                let r = i.mem_srsrc() as usize;
                let mut a = i.mem_vaddr();
                let mut w = vec![FETCH, i.enc as u64, self.s[r], self.s[r + 1], self.s[r + 2], self.s[r + 3], i.buf_offset() as u64, self.get(i, i.buf_soffset())?];
                if i.enc == Enc::Mtbuf {
                    w.push((i.mtbuf_dfmt() | i.mtbuf_nfmt() << 8) as u64);
                }
                w.push(i.buf_idxen() as u64 | (i.buf_offen() as u64) << 1);
                if i.buf_idxen() {
                    w.push(self.v[a as usize]);
                    a += 1;
                }
                if i.buf_offen() {
                    w.push(self.v[a as usize]);
                }
                // (How many it takes doesn't change what each is; bytes and shorts are another kind.)
                let (kind, n) = match i.op {
                    0..=3 => (0, i.op + 1),
                    12..=15 => (12, [1, 2, 4, 3][i.op as usize & 3]),
                    o => (o as u64, 1),
                };
                w.push(kind);
                let x = self.make(&w);
                for k in 0..n {
                    let y = self.make(&[x, k as u64]);
                    self.put(i.mem_vdata() + k, y)?;
                }
                Ok(())
            }
            Enc::Vintrp => {
                let q = p.pixel_inputs.get(i.interp_attr() as usize).ok_or("an input that isn't there")?;
                let w = [INPUT, i.op as u64, q.semantic as u64, i.interp_chan() as u64, (q.flat as u64) | (q.custom as u64) << 1 | (q.linear as u64) << 2 | (q.default as u64) << 4, if i.op == 2 { i.interp_vsrc() as u64 } else { self.v[i.interp_vsrc() as usize] }, if i.op == 1 { self.v[i.vdst() as usize] } else { 0 }];
                self.out.hands.insert(q.semantic, 1);
                let x = self.make(&w);
                self.put(i.vdst(), x)
            }
            Enc::Exp => {
                let t = i.exp_target();
                let mut w = vec![EXPORT, i.exp_en() as u64, i.exp_compr() as u64];
                for k in 0..4 {
                    // (Two halves in one register each, for the first and the third pair of channels.)
                    let named = if i.exp_compr() { k < 2 && i.exp_en() >> (2 * k) & 3 != 0 } else { i.exp_en() >> k & 1 != 0 };
                    w.push(if named { self.v[i.exp_vsrc(k) as usize] } else { 0 });
                }
                if !self.whole {
                    let e = self.exec();
                    w.push(e);
                }
                let x = self.make(&w);
                match (p.stage, t) {
                    (Stage::Vertex, 12) => self.out.position = x,
                    (Stage::Vertex, 13..=15) => return Err("more than a position".into()),
                    (Stage::Vertex, 32..=63) => {
                        for q in p.exports.iter().filter(|q| q.index as u32 == t - 32) {
                            self.out.hands.insert(q.semantic, x);
                        }
                    }
                    (Stage::Pixel, 0..=8) => {
                        self.out.exports |= i.exp_en() != 0;
                        self.out.all = mix(&[self.out.all, t as u64, x]);
                    }
                    // (No target: the pixel is done, dropped where its lane isn't at work.)
                    (Stage::Pixel, 9) => {
                        let e = if self.whole { 0 } else { self.exec() };
                        self.out.all = mix(&[self.out.all, 9, e]);
                    }
                    _ => return Err(format!("an export to {t}")),
                }
                self.out.kills |= p.stage == Stage::Pixel && !self.whole;
                Ok(())
            }
            Enc::Mimg => {
                // Loads, samples, gathers (four values of one channel).
                let gather = (64..96).contains(&i.op);
                if !(i.op <= 1 || (32..64).contains(&i.op) || gather) || i.w0 >> 16 & 3 != 0 {
                    return Err(i.name());
                }
                let shape = self.images.iter().find(|x| x.0 == i.pc).ok_or("an image without a shape")?.1.shape;
                // (Which way an address is meant, whole texels or not, an array: bits of the instruction.)
                let mut w = vec![IMAGE, i.op as u64, (i.w0 >> 12 & 0xF) as u64 | (shape as u64) << 8, if gather { i.mimg_dmask() as u64 } else { 0 }];
                let (t, s, a) = (i.mem_srsrc() as usize, i.mimg_ssamp() as usize, i.mem_vaddr() as usize);
                w.extend_from_slice(self.s.get(t..t + if i.w0 >> 15 & 1 == 0 { 8 } else { 4 }).ok_or("an image's registers")?);
                if i.op >= 32 {
                    w.extend_from_slice(self.s.get(s..s + 4).ok_or("a sampler's registers")?);
                }
                w.extend_from_slice(self.v.get(a..a + crate::emit::image_address(i, shape) as usize).ok_or("an address's registers")?);
                let x = self.make(&w);
                let which = if gather { 15 } else { i.mimg_dmask() };
                for (k, c) in (0..4).filter(|c| which >> c & 1 != 0).enumerate() {
                    let y = self.make(&[x, c]);
                    self.put(i.mem_vdata() + k as u16, y)?;
                }
                Ok(())
            }
            Enc::Sopp => match i.op {
                // nop, waitcnt, sethalt..., the performance counters' marks
                0 | 12 | 13 | 15 | 20..=23 => Ok(()),
                _ => Err(i.name()),
            },
            // (A value of another pixel of the four.)
            Enc::Ds if i.op == 53 && p.stage == Stage::Pixel && !i.ds_gds() => {
                let x = self.make(&[LANE, 1 << 32 | (i.ds_offset0() | i.ds_offset1() << 8) as u64, self.v[i.ds_addr() as usize]]);
                self.put(i.vdst(), x)
            }
            Enc::Ds | Enc::Flat => Err(i.name()),
        }
    }
}

/// Whether a pixel program does nothing from there on but end with every pixel dropped: where it goes once its tests have left none.
fn ends_empty(code: &[Inst], from: u32) -> bool {
    let mut dropped = false;
    for i in code.iter().filter(|i| i.pc >= from) {
        match i.enc {
            Enc::Sopp if i.is_endpgm() => return dropped,
            Enc::Sopp if matches!(i.op, 0 | 12) => {}
            Enc::Sop1 if i.op == 4 && i.sdst() == 126 && i.ssrc0() == 128 => dropped = true,
            Enc::Exp if i.exp_target() == 9 && i.exp_en() == 0 => {}
            _ => return false,
        }
    }
    false
}

/// What a program does; an error where that isn't worked out.
pub fn of(p: &Program) -> R<Does> {
    if p.stage == Stage::Compute {
        return Err("a compute program".into());
    }
    let code = gcn::decode_program(&p.code).map_err(|x| x.0)?;
    let mut leaps = false;
    let mut s = State { made: HashMap::new(), again: HashMap::new(), moves: HashMap::new(), at: 0, s: [0; 128], scc: mix(&[REGISTER, 200]), v: [0; 256], whole: true, images: crate::image_uses(&p.code, p.user_registers())?, out: Does::default() };
    for (k, x) in s.s.iter_mut().enumerate() {
        *x = mix(&[REGISTER, k as u64]);
    }
    for (k, x) in s.v.iter_mut().enumerate() {
        *x = mix(&[LANE, k as u64]);
    }
    for i in &code {
        if i.is_endpgm() {
            // (What pixel programs are given besides their inputs is read from registers by its place: programs with others aren't the same.)
            let given = if p.stage == Stage::Pixel { p.registers.get(7).copied().unwrap_or(0) as u64 } else { 0 };
            s.out.all = mix(&[s.out.all, given]);
            if p.stage == Stage::Vertex && !leaps && s.out.position != 0 {
                s.out.needs = s.needs(s.out.position);
            }
            return Ok(s.out);
        }
        s.at = i.pc;
        if let Some(to) = i.branch_target() {
            leaps = true;
            // (A leap over what no lane is at work for changes nothing: what is written there is written by the lanes at work. Nor does one to where a
            // pixel program ends with everything dropped: its tests have left no pixel then.)
            if to > i.pc && (i.op == 8 || i.op == 4 && p.stage == Stage::Pixel && ends_empty(&code, to)) {
                continue;
            }
            return Err(format!("{} {}", i.name(), if to > i.pc { "forward" } else { "back" }));
        }
        s.run(i, p)?;
    }
    Err("no end".into())
}
