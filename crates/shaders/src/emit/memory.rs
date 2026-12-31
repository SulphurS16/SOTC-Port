//! Memory: the program follows its own pointers on the card.
//!
//! An address of the game becomes an address of the card by one look in a small table (the first rows of the globals, one for
//! each 4 GiB of the game's address space): where that window begins for the card. The address's lower half is added. Scalar
//! loads have no bounds, as on the console. Buffers are read by their V#: base, stride, number of elements and format, all as
//! the program holds them in registers; reads past the end, and those of lanes switched off, go to a spot of zeros; writes
//! past the end are left out.
//!
//! A wild address costs us the card. The programs read none, but ours run where the console's don't: lanes that are done go on
//! with their group, and what they take from "the first lane at work" is rubbish when none is. So addresses that come out of
//! such a computation, and only those (`trusted`), are held against what their window shows (`Options::guard`); outside it the
//! same holds as past a buffer's end. Plain pointers, followed from the registers, are what they are on the console.

use super::formats::{ANY_FORMAT, MOST_FORMATS};
use super::{HashMap, R, T, e, ok, sources};
use crate::program::Stage;
use crate::{GLOBALS_BINDING, GLOBALS_ROWS, ROW_ZEROS, WINDOWS};
use gcn::analysis::{Plan, Prov, Ptr, ResKind};
use gcn::{Enc, Inst};
use rspirv::dr::{Instruction, Operand};
use rspirv::spirv::{self, BuiltIn, Decoration, GlslStd450Op as GLOp, MemoryAccess, StorageClass, Word};

/// Where the analysis is told the program lies: addresses from here on are the program's own constants.
pub const CODE_BASE: u64 = 0x6C00_0000_0000;

#[derive(Default)]
pub struct Memory {
    globals: Word,
    user: Word,
    /// Pointer types: to a run of words nothing in the program writes, to one that may be written, to a single word.
    read_ptr: Word,
    write_ptr: Word,
    word: Word,
    /// Decode a formatted element's words: (its first four words, its first byte's place in the first, the V#'s last word) -> four
    /// register values. One for formats the V# names while running, which the driver is asked not to copy into each load; one for
    /// formats the instruction names, which it copies and folds.
    decode: Option<Word>,
    decode_fixed: Option<Word>,
    /// Writes one: (address, four register values, how many the instruction has, the V#'s last word).
    store: Option<Word>,
    /// The program's own bytes from its first table on, where it reads them by address: the constant, which word of them it begins with, how many.
    image: Option<(Word, u32, u32)>,
    /// Block-local: addresses already turned into the card's, V#s already taken apart.
    block: Option<usize>,
    addresses: HashMap<(Word, Word), Word>,
    /// Of addresses of the card: the row of their window, which says where what it shows ends.
    rows: HashMap<Word, Word>,
    sharps: HashMap<[Word; 4], Sharp>,
    /// The program's name and the instruction under way, for `nulls`.
    pub name: u64,
    pub pc: u32,
    /// The program stores to memory.
    pub writes: bool,
    /// The descriptions whose formats are constants of the pipeline's making (`formats`): where each one's last word comes from, and its constant.
    pub formats: Vec<(Prov, Word)>,
}

impl Memory {
    pub fn of(p: &crate::Program) -> Memory {
        Memory { name: if nulls() { crate::program::hash(&p.code) } else { 0 }, ..Default::default() }
    }
}

#[derive(Clone, Copy)]
struct Sharp {
    /// The base as the card's address.
    base: Word,
    /// The base's lowest word (for the place of bytes and shorts in their word).
    low: Word,
    stride: Word,
    records: Word,
    format: Word,
}

fn declare_type(tr: &mut T, op: spirv::Op, operands: Vec<Operand>) -> Word {
    let id = tr.b.id();
    tr.b.module_mut().types_global_values.push(Instruction::new(op, None, Some(id), operands));
    id
}

/// The globals' block and the user registers (push constants).
pub fn declare(tr: &mut T) -> R<()> {
    let u = tr.t.u32;
    let n = tr.u(if tr.pages { crate::ROW_PAGES + 1 } else if tr.wishes || tr.heat { crate::ROW_WISHES + 1 } else { GLOBALS_ROWS + if tr.variant.last.is_some() { 2 } else { 0 } });
    let arr = declare_type(tr, spirv::Op::TypeArray, vec![Operand::IdRef(tr.t.v4u), Operand::IdRef(n)]);
    tr.b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(16)]);
    let st = declare_type(tr, spirv::Op::TypeStruct, vec![Operand::IdRef(arr)]);
    tr.b.decorate(st, Decoration::Block, []);
    tr.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let pt = tr.b.type_pointer(None, StorageClass::Uniform, st);
    let v = tr.global_var(pt, StorageClass::Uniform);
    tr.b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    tr.b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(GLOBALS_BINDING)]);
    tr.mem.globals = v;
    // User registers: 16 words for the vertex or compute program, then 16 for the pixel program.
    let n = tr.u(16);
    let arr = declare_type(tr, spirv::Op::TypeArray, vec![Operand::IdRef(u), Operand::IdRef(n)]);
    tr.b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let st = declare_type(tr, spirv::Op::TypeStruct, vec![Operand::IdRef(arr)]);
    tr.b.decorate(st, Decoration::Block, []);
    tr.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(if tr.spec.stage == Stage::Pixel { 64 } else { 0 })]);
    let pt = tr.b.type_pointer(None, StorageClass::PushConstant, st);
    tr.mem.user = tr.global_var(pt, StorageClass::PushConstant);
    // Runs of words behind an address.
    for write in [false, true] {
        let arr = declare_type(tr, spirv::Op::TypeRuntimeArray, vec![Operand::IdRef(u)]);
        tr.b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
        let st = declare_type(tr, spirv::Op::TypeStruct, vec![Operand::IdRef(arr)]);
        tr.b.decorate(st, Decoration::Block, []);
        tr.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        if !write {
            tr.b.member_decorate(st, 0, Decoration::NonWritable, []);
        }
        let p = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, st);
        if write { tr.mem.write_ptr = p } else { tr.mem.read_ptr = p }
    }
    tr.mem.word = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
    Ok(())
}

fn k64(tr: &mut T, v: u64) -> Word {
    tr.b.constant_bit64(tr.t.u64, v)
}

/// A row of the globals; `row` is a value.
fn global_at(tr: &mut T, row: Word) -> R<Word> {
    let pt = tr.b.type_pointer(None, StorageClass::Uniform, tr.t.v4u);
    let (z, g) = (tr.u(0), tr.mem.globals);
    let p = e(tr.b.access_chain(pt, None, g, [z, row]))?;
    e(tr.b.load(tr.t.v4u, None, p, None, []))
}
pub fn global(tr: &mut T, row: u32) -> R<Word> {
    let r = tr.u(row);
    global_at(tr, r)
}

/// The first two words of a row as a 64-bit number.
pub(crate) fn row64(tr: &mut T, row: Word) -> R<Word> {
    let v = e(tr.b.vector_shuffle(tr.t.v2u, None, row, row, [0, 1]))?;
    e(tr.b.bitcast(tr.t.u64, None, v))
}

pub fn user_register(tr: &mut T, i: u32) -> R<Word> {
    let pt = tr.b.type_pointer(None, StorageClass::PushConstant, tr.t.u32);
    let (z, k, v) = (tr.u(0), tr.u(i), tr.mem.user);
    let p = e(tr.b.access_chain(pt, None, v, [z, k]))?;
    e(tr.b.load(tr.t.u32, None, p, None, []))
}

/// Of many dispatches in one (`Variant::many`): the registers of the one this group belongs to, and which of its groups it is.
pub fn many(tr: &mut T) -> R<([Word; 16], Word)> {
    let u = tr.t.u32;
    let mut at = [0; 2];
    for (k, a) in at.iter_mut().enumerate() {
        let (lo, hi) = (user_register(tr, 2 * k as u32)?, user_register(tr, 2 * k as u32 + 1)?);
        let v = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
        *a = e(tr.b.bitcast(tr.t.u64, None, v))?;
    }
    let group = tr.input(tr.t.v3u, Some(BuiltIn::WorkgroupId), None);
    let group = e(tr.b.load(tr.t.v3u, None, group, None, []))?;
    let n = e(tr.b.composite_extract(u, None, group, [0]))?;
    let (four, size, low, half) = (tr.u(4), tr.u(crate::MANY_WORDS * 4), tr.u(0xFFFF), tr.u(16));
    let n = e(tr.b.i_mul(u, None, n, four))?;
    let p = offset(tr, at[1], n)?;
    let which = load(tr, p, 0, 1, false)?[0];
    let group = e(tr.b.shift_right_logical(u, None, which, half))?;
    let which = e(tr.b.bitwise_and(u, None, which, low))?;
    let n = e(tr.b.i_mul(u, None, which, size))?;
    let p = offset(tr, at[0], n)?;
    let w = load(tr, p, 0, 18, false)?;
    let (wide, high) = (w[16], w[17]);
    let x = e(tr.b.u_mod(u, None, group, wide))?;
    let row = e(tr.b.u_div(u, None, group, wide))?;
    let y = e(tr.b.u_mod(u, None, row, high))?;
    let z = e(tr.b.u_div(u, None, row, high))?;
    let g = e(tr.b.composite_construct(tr.t.v3u, None, [x, y, z]))?;
    Ok((std::array::from_fn(|i| w[i]), g))
}

fn sync(tr: &mut T) {
    let b = tr.block();
    if tr.mem.block != b {
        tr.mem.block = b;
        tr.mem.addresses.clear();
        tr.mem.sharps.clear();
    }
}

/// A test (`SOTC_NULLS=1`): programs write down in the probes' buffer who follows an address of a window without memory (that is where the first one leads, which never has any): the program, the
/// instruction, the address (`gnm::watch::nulls`). Never with kept translations (`SOTC_KEEP_TRANSLATIONS=0`, `GPU_COLD=1`): nothing there says that they are others.
fn nulls() -> bool {
    static WITH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WITH.get_or_init(|| std::env::var("SOTC_NULLS").is_ok_and(|v| v == "1"))
}
fn astray(tr: &mut T, lo: Word, hi: Word) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let (m, zero) = (tr.u(WINDOWS - 1), tr.u(0));
    let n = e(tr.b.bitwise_and(u, None, hi, m))?;
    let (its, empty) = (global_at(tr, n)?, global_at(tr, zero)?);
    let (its, empty) = (row64(tr, its)?, row64(tr, empty)?);
    let none = e(tr.b.i_equal(bt, None, its, empty))?;
    let act = tr.active()?;
    let act = e(tr.b.logical_and(bt, None, act, none))?;
    let (name, pc) = (tr.mem.name, tr.mem.pc);
    // (A row for each instruction: the program, the instruction, the address's upper half, the lowest and highest lower ones, how often.)
    let slot = ((name ^ (pc as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0x100_0000_01B3) >> 40) as u32 % 2047;
    super::lanes::guarded(tr, act, &mut |tr| {
        let row = global(tr, crate::ROW_IMAGES)?;
        let v = e(tr.b.vector_shuffle(tr.t.v2u, None, row, row, [2, 3]))?;
        let list = e(tr.b.bitcast(tr.t.u64, None, v))?;
        let by = k64(tr, slot as u64 * 32);
        let at = e(tr.b.i_add(tr.t.u64, None, list, by))?;
        for (j, v) in [tr.u((name >> 32) as u32), tr.u(pc), hi].into_iter().enumerate() {
            let p = word_ptr(tr, at, j as u32)?;
            store(tr, p, v)?;
        }
        let (s, z, one, all) = (tr.u(spirv::Scope::Device as u32), tr.u(0), tr.u(1), tr.u(u32::MAX));
        // (The lowest one upside down: the buffer begins as zeros.)
        let down = e(tr.b.i_sub(u, None, all, lo))?;
        for (j, v) in [(3, down), (4, lo)] {
            let p = word_ptr(tr, at, j)?;
            e(tr.b.atomic_u_max(u, None, p, s, z, v))?;
        }
        let p = word_ptr(tr, at, 5)?;
        e(tr.b.atomic_i_add(u, None, p, s, z, one))?;
        Ok(())
    })
}

/// The card's address of the game's address (hi, lo).
fn address(tr: &mut T, lo: Word, hi: Word) -> R<Word> {
    sync(tr);
    if let Some(&a) = tr.mem.addresses.get(&(lo, hi)) {
        return Ok(a);
    }
    if nulls() {
        astray(tr, lo, hi)?;
        sync(tr);
    }
    let m = tr.u(WINDOWS - 1);
    let w = e(tr.b.bitwise_and(tr.t.u32, None, hi, m))?;
    let row = global_at(tr, w)?;
    let window = row64(tr, row)?;
    let a = offset(tr, window, lo)?;
    tr.mem.rows.insert(a, row);
    tr.mem.addresses.insert((lo, hi), a);
    Ok(a)
}

/// `n` words behind a pointer of the game's, `at` bytes from there.
pub(super) fn words_at(tr: &mut T, p: [Word; 2], at: u32, n: u32) -> R<Vec<Word>> {
    let a = address(tr, p[0], p[1])?;
    load(tr, a, at / 4, n, true)
}

/// Whether the address an instruction uses is followed from the registers by known steps: then it is right wherever the console
/// would run this.
fn trusted(tr: &T, ins: &Inst) -> bool {
    if !tr.options.guard {
        return true;
    }
    let plan = tr.plan;
    if plan.inst_load.contains_key(&ins.pc) {
        return true;
    }
    if plan.inst_dyn.contains_key(&ins.pc) {
        return false;
    }
    let known = |p: &Prov| !matches!(p, Prov::Unknown | Prov::DynLo(_) | Prov::DynHi(_));
    let base = plan.inst_res.get(&ins.pc).and_then(|r| plan.resources.get(r.0)).is_some_and(|r| r.kind == ResKind::Buffer && r.dwords.iter().take(2).all(known));
    // (A pointer is as good as what is added to it.)
    base && (ins.enc != Enc::Smrd || ins.op >= 8 || ins.smrd_const_offset().is_some())
}

/// Whether an address lies in what its window shows.
fn shown(tr: &mut T, at: Word) -> R<Word> {
    let row = *tr.mem.rows.get(&at).ok_or("an address without its window")?;
    let v = e(tr.b.vector_shuffle(tr.t.v2u, None, row, row, [2, 3]))?;
    let end = e(tr.b.bitcast(tr.t.u64, None, v))?;
    e(tr.b.u_less_than(tr.t.bool_, None, at, end))
}
/// The address, or that of the spot of zeros.
fn guarded(tr: &mut T, at: Word) -> R<Word> {
    let c = shown(tr, at)?;
    let spot = global(tr, ROW_ZEROS)?;
    let spot = row64(tr, spot)?;
    e(tr.b.select(tr.t.u64, None, c, at, spot))
}

/// Loads `n` words at `at` (the card's address) + 4 * `first`; `shared`: memory the program may itself write.
fn load(tr: &mut T, at: Word, first: u32, n: u32, shared: bool) -> R<Vec<Word>> {
    let ty = if shared { tr.mem.write_ptr } else { tr.mem.read_ptr };
    let p = e(tr.b.convert_u_to_ptr(ty, None, at))?;
    let (u, pw) = (tr.t.u32, tr.mem.word);
    let mut out = Vec::with_capacity(n as usize);
    for k in 0..n {
        let (z, i) = (tr.u(0), tr.u(first + k));
        let q = e(tr.b.access_chain(pw, None, p, [z, i]))?;
        out.push(e(tr.b.load(u, None, q, Some(MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]))?);
    }
    Ok(out)
}

/// A pointer to the word at `at` + 4 * `k`, for stores and atomics.
/// The word of a list whose address is in the first two words of a row takes the lower of what it has and `v`.
pub(crate) fn lower(tr: &mut T, row: Word, index: Word, v: Word) -> R<()> {
    let (at, four) = (row64(tr, row)?, tr.u(4));
    let by = e(tr.b.i_mul(tr.t.u32, None, index, four))?;
    let by = e(tr.b.u_convert(tr.t.u64, None, by))?;
    let at = e(tr.b.i_add(tr.t.u64, None, at, by))?;
    let (p, s, z) = (word_ptr(tr, at, 0)?, tr.u(spirv::Scope::Device as u32), tr.u(0));
    e(tr.b.atomic_u_min(tr.t.u32, None, p, s, z, v))?;
    Ok(())
}

/// Writes down which blocks were read (`Options::heat`), by their numbers: zero into the word of each.
pub(crate) fn marks(tr: &mut T, l: &[Word]) -> R<()> {
    if l.is_empty() {
        return Ok(());
    }
    let row = global(tr, crate::ROW_WISHES)?;
    let (list, back) = (row64(tr, row)?, k64(tr, crate::HEAT_BYTES as u64));
    let list = e(tr.b.i_sub(tr.t.u64, None, list, back))?;
    let (four, zero) = (tr.u(4), tr.u(0));
    for &n in l {
        let i = e(tr.b.i_mul(tr.t.u32, None, n, four))?;
        let by = e(tr.b.u_convert(tr.t.u64, None, i))?;
        let at = e(tr.b.i_add(tr.t.u64, None, list, by))?;
        let p = word_ptr(tr, at, 0)?;
        store(tr, p, zero)?;
    }
    Ok(())
}

/// Where the data at an address of the game's lies that may be one of the windows whose pages lie anywhere (`ROW_PAGES`); `a`: where it would be as any other.
fn paged(tr: &mut T, lo: Word, hi: Word, a: Word) -> R<Word> {
    let (u, v2, bt, w) = (tr.t.u32, tr.t.v2u, tr.t.bool_, tr.t.u64);
    let (one, k, shift, wide, zero, eight) = (tr.u(1), tr.u(crate::STILL), tr.u(crate::PAGE_SHIFT), tr.u(32 - crate::PAGE_SHIFT), tr.u(0), tr.u(8));
    let group = e(tr.b.shift_right_logical(u, None, hi, one))?;
    let is = e(tr.b.i_equal(bt, None, group, k))?;
    let window = e(tr.b.bitwise_and(u, None, hi, one))?;
    let window = e(tr.b.shift_left_logical(u, None, window, wide))?;
    let page = e(tr.b.shift_right_logical(u, None, lo, shift))?;
    let page = e(tr.b.bitwise_or(u, None, window, page))?;
    let page = e(tr.b.select(u, None, is, page, zero))?;
    let table = global(tr, crate::ROW_PAGES)?;
    let table = row64(tr, table)?;
    let by = e(tr.b.i_mul(u, None, page, eight))?;
    let row = offset(tr, table, by)?;
    let r = load(tr, row, 0, 2, false)?;
    let (half, sixteen, low) = (tr.u(0xFFFF), tr.u(16), tr.u((1 << crate::PAGE_SHIFT) - 1));
    if tr.heat {
        let n = e(tr.b.shift_right_logical(u, None, r[1], sixteen))?;
        tr.touched.push(n);
    }
    let high = e(tr.b.bitwise_and(u, None, r[1], half))?;
    let at = e(tr.b.composite_construct(v2, None, [r[0], high]))?;
    let at = e(tr.b.bitcast(w, None, at))?;
    let rest = e(tr.b.bitwise_and(u, None, lo, low))?;
    let rest = e(tr.b.u_convert(w, None, rest))?;
    let at = e(tr.b.i_add(w, None, at, rest))?;
    let at = e(tr.b.select(w, None, is, at, a))?;
    // (What its window shows ends nowhere for these: `shown`.)
    if let Some(&row) = tr.mem.rows.get(&a) {
        let all = tr.u(u32::MAX);
        let c: Vec<Word> = (0..4).map(|i| e(tr.b.composite_extract(u, None, row, [i]))).collect::<R<_>>()?;
        let (x, y) = (e(tr.b.select(u, None, is, all, c[2]))?, e(tr.b.select(u, None, is, all, c[3]))?);
        let row = e(tr.b.composite_construct(tr.t.v4u, None, [c[0], c[1], x, y]))?;
        tr.mem.rows.insert(at, row);
    }
    Ok(at)
}

fn word_ptr(tr: &mut T, at: Word, k: u32) -> R<Word> {
    let p = e(tr.b.convert_u_to_ptr(tr.mem.write_ptr, None, at))?;
    let (z, i, pw) = (tr.u(0), tr.u(k), tr.mem.word);
    e(tr.b.access_chain(pw, None, p, [z, i]))
}

fn store(tr: &mut T, p: Word, v: Word) -> R<()> {
    ok(tr.b.store(p, v, Some(MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]))
}

fn offset(tr: &mut T, at: Word, by: Word) -> R<Word> {
    let b = e(tr.b.u_convert(tr.t.u64, None, by))?;
    let a = e(tr.b.i_add(tr.t.u64, None, at, b))?;
    if let Some(&row) = tr.mem.rows.get(&at) {
        tr.mem.rows.insert(a, row);
    }
    Ok(a)
}

/// The card's address of note `n` (four words each) of those whose address stands in user registers `r`, `r + 1`.
pub(crate) fn note(tr: &mut T, r: u32, n: Word) -> R<Word> {
    let (lo, hi) = (user_register(tr, r)?, user_register(tr, r + 1)?);
    let v = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
    let list = e(tr.b.bitcast(tr.t.u64, None, v))?;
    let k = tr.u(16);
    let by = e(tr.b.i_mul(tr.t.u32, None, n, k))?;
    offset(tr, list, by)
}
/// Words the program may write itself, at the card's address `at`; word `k` there.
pub(crate) fn words(tr: &mut T, at: Word, n: u32) -> R<Vec<Word>> {
    load(tr, at, 0, n, true)
}
pub(crate) fn put(tr: &mut T, at: Word, k: u32, v: Word) -> R<()> {
    let p = word_ptr(tr, at, k)?;
    store(tr, p, v)
}

/// Two words: number `n` of the list whose address (the card's) stands in registers `r`, `r + 1`.
pub fn record(tr: &mut T, r: u32, n: Word) -> R<Word> {
    let (lo, hi) = (tr.sreg(r)?, tr.sreg(r + 1)?);
    let v = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
    let list = e(tr.b.bitcast(tr.t.u64, None, v))?;
    let k = tr.u(8);
    let by = e(tr.b.i_mul(tr.t.u32, None, n, k))?;
    let at = offset(tr, list, by)?;
    let w = load(tr, at, 0, 2, false)?;
    e(tr.b.composite_construct(tr.t.v2u, None, [w[0], w[1]]))
}

/// Counts the lanes at work here in word 2 * `i` of the probes' buffer, and keeps a register of one of them in the next.
pub fn probe(tr: &mut T, i: u32, reg: Option<u16>) -> R<()> {
    let mut act = tr.active()?;
    for (r, v) in tr.variant.probe_lanes.clone() {
        let (x, k) = (tr.vreg(r as u32)?, tr.u(v));
        let same = e(tr.b.i_equal(tr.t.bool_, None, x, k))?;
        act = e(tr.b.logical_and(tr.t.bool_, None, act, same))?;
    }
    super::lanes::guarded(tr, act, &mut |tr| {
        let row = global(tr, crate::ROW_IMAGES)?;
        let v = e(tr.b.vector_shuffle(tr.t.v2u, None, row, row, [2, 3]))?;
        let at = e(tr.b.bitcast(tr.t.u64, None, v))?;
        let (p, one) = (word_ptr(tr, at, 2 * i)?, tr.u(1));
        let (s, z) = (tr.u(spirv::Scope::Device as u32), tr.u(0));
        e(tr.b.atomic_i_add(tr.t.u32, None, p, s, z, one))?;
        if let Some(r) = reg {
            let p = word_ptr(tr, at, 2 * i + 1)?;
            if r >= 512 {
                // (The largest magnitude over all lanes, of a vector register: infinities and NaNs above every number.)
                let v = tr.vreg(r as u32 - 512)?;
                let m = tr.u(0x7fff_ffff);
                let a = e(tr.b.bitwise_and(tr.t.u32, None, v, m))?;
                e(tr.b.atomic_u_max(tr.t.u32, None, p, s, z, a))?;
            } else {
                let v = if r >= 256 { tr.vreg(r as u32 - 256)? } else { tr.sreg(r as u32)? };
                store(tr, p, v)?;
            }
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Scalar memory

pub fn scalar(tr: &mut T, ins: &Inst) -> R<()> {
    let n = match ins.op & 7 {
        k @ 0..=4 => 1 << k,
        _ => 0,
    };
    if ins.op >= 29 {
        // (s_dcache_inv; s_memtime: no clock here.)
        if ins.op == 30 {
            let z = tr.u(0);
            tr.set_sreg(ins.sdst() as u32, z)?;
            tr.set_sreg(ins.sdst() as u32 + 1, z)?;
        }
        return Ok(());
    }
    let (d, s) = (ins.sdst() as u32, ins.smrd_sbase() as u32);
    if ins.op < 8 {
        let (lo, hi) = (tr.sreg(s)?, tr.sreg(s + 1)?);
        let base = address(tr, lo, hi)?;
        let trusted = trusted(tr, ins);
        let v = match ins.smrd_const_offset() {
            Some(b) if trusted => load(tr, base, b / 4, n, false)?,
            o => {
                let o = match o {
                    Some(b) => tr.u(b),
                    None => tr.sreg(ins.smrd_offset())?,
                };
                let a = offset(tr, base, o)?;
                let a = if trusted { a } else { guarded(tr, a)? };
                load(tr, a, 0, n, false)?
            }
        };
        for (k, v) in v.into_iter().enumerate() {
            tr.set_sreg(d + k as u32, v)?;
        }
        return Ok(());
    }
    if let Some([at, w1, w2, _]) = own_constants(tr.plan, ins) {
        let (u, bt) = (tr.t.u32, tr.t.bool_);
        let bytes = tr.u(w2.saturating_mul((w1 >> 16 & 0x3FFF).max(1)));
        let o = match ins.smrd_const_offset() {
            Some(b) => tr.u(b),
            None => tr.sreg(ins.smrd_offset())?,
        };
        let mut v = Vec::new();
        for j in 0..n {
            let (kj, k, two, z) = (tr.u(j * 4), tr.u(at + j * 4), tr.u(2), tr.u(0));
            let within = e(tr.b.i_add(u, None, o, kj))?;
            let inside = e(tr.b.u_less_than(bt, None, within, bytes))?;
            let i = e(tr.b.i_add(u, None, o, k))?;
            let i = e(tr.b.shift_right_logical(u, None, i, two))?;
            let x = own_word(tr, i)?;
            v.push(e(tr.b.select(u, None, inside, x, z))?);
        }
        for (j, x) in v.into_iter().enumerate() {
            tr.set_sreg(d + j as u32, x)?;
        }
        return Ok(());
    }
    // s_buffer_load: through a V#; its words past the end are zero.
    let sh = sharp(tr, s)?;
    let bytes = extent(tr, &sh)?;
    let (off, at, k) = match ins.smrd_const_offset() {
        Some(b) => (tr.u(b), sh.base, b / 4),
        None => {
            let o = tr.sreg(ins.smrd_offset())?;
            (o, offset(tr, sh.base, o)?, 0)
        }
    };
    let (bt, u) = (tr.t.bool_, tr.t.u32);
    let (at, k) = if trusted(tr, ins) {
        (at, k)
    } else {
        let b = tr.u(k * 4);
        let at = offset(tr, at, b)?;
        (guarded(tr, at)?, 0)
    };
    for (j, v) in load(tr, at, k, n, false)?.into_iter().enumerate() {
        let kj = tr.u(j as u32 * 4);
        let o = e(tr.b.i_add(u, None, off, kj))?;
        let inside = e(tr.b.u_less_than(bt, None, o, bytes))?;
        let z = tr.u(0);
        let v = e(tr.b.select(u, None, inside, v, z))?;
        tr.set_sreg(d + j as u32, v)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Buffers

/// The format a load reads by: the last word of the V#, or the constant the pipeline was made with for it (`formats`: vertex programs).
fn specialized(tr: &mut T, ins: &Inst, w3: Word) -> R<Word> {
    if tr.spec.stage != Stage::Vertex {
        return Ok(w3);
    }
    let Some(from) = tr.plan.inst_res.get(&ins.pc).and_then(|r| tr.plan.resources.get(r.0)).and_then(|r| r.dwords.get(3)).filter(|p| sources::followed(p)).cloned() else { return Ok(w3) };
    let c = match tr.mem.formats.iter().find(|x| x.0 == from) {
        Some(x) => x.1,
        None if tr.mem.formats.len() == MOST_FORMATS => return Ok(w3),
        None => {
            let c = tr.b.spec_constant_bit32(tr.t.u32, ANY_FORMAT);
            tr.b.decorate(c, Decoration::SpecId, [Operand::LiteralBit32(tr.mem.formats.len() as u32)]);
            tr.mem.formats.push((from, c));
            c
        }
    };
    let any = tr.u(ANY_FORMAT);
    let open = e(tr.b.i_equal(tr.t.bool_, None, c, any))?;
    e(tr.b.select(tr.t.u32, None, open, w3, c))
}

/// The V# in registers `s`..`s + 3`.
fn sharp(tr: &mut T, s: u32) -> R<Sharp> {
    let w = [tr.sreg(s)?, tr.sreg(s + 1)?, tr.sreg(s + 2)?, tr.sreg(s + 3)?];
    sync(tr);
    if let Some(&x) = tr.mem.sharps.get(&w) {
        return Ok(x);
    }
    let u = tr.t.u32;
    let (k16, k14, ffff) = (tr.u(16), tr.u(14), tr.u(0xFFFF));
    let hi = e(tr.b.bitwise_and(u, None, w[1], ffff))?;
    let mut base = address(tr, w[0], hi)?;
    if tr.pages {
        base = paged(tr, w[0], hi, base)?;
    }
    let stride = e(tr.b.bit_field_u_extract(u, None, w[1], k16, k14))?;
    let x = Sharp { base, low: w[0], stride, records: w[2], format: w[3] };
    tr.mem.sharps.insert(w, x);
    Ok(x)
}

/// A buffer's size in bytes (elements count in strides where there is one), no more than 4 GiB - 1.
fn extent(tr: &mut T, s: &Sharp) -> R<Word> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let one = tr.u(1);
    let k = tr.glsl2(u, GLOp::UMax, s.stride, one)?;
    let st = tr.b.type_struct([u, u]);
    let m = e(tr.b.u_mul_extended(st, None, s.records, k))?;
    let lo = e(tr.b.composite_extract(u, None, m, [0]))?;
    let hi = e(tr.b.composite_extract(u, None, m, [1]))?;
    let z = tr.u(0);
    let fits = e(tr.b.i_equal(bt, None, hi, z))?;
    let all = tr.u(u32::MAX);
    e(tr.b.select(u, None, fits, lo, all))
}

/// What a word of a V# is where the program makes it out of its own address and plain numbers. (The analysis keeps such an address as a pointer with what is added to it. Until 2026-12-31 only plain
/// numbers were taken here, and all 120 tables of the 102 programs that have one were read as zeros: the sun's shadows went from one distance to the next in a line instead of over 1, 2, 4 and 8 m.)
fn own_number(p: &Prov) -> Option<u32> {
    match p {
        Prov::Const(c) => Some(*c),
        Prov::PtrLo(Ptr::Abs(a), by) => Some(a.wrapping_add(*by as u64) as u32),
        Prov::PtrHi(Ptr::Abs(a), by) => Some((a.wrapping_add(*by as u64) >> 32) as u32),
        Prov::Op(o, ab) => Some(o.apply(own_number(&ab.0)?, own_number(&ab.1)?)),
        _ => None,
    }
}

/// Of an instruction whose V# the program made from the program counter: the place in the program's own bytes it names, and its other three words.
fn own_constants(plan: &Plan, ins: &Inst) -> Option<[u32; 4]> {
    let &(r, _) = plan.inst_res.get(&ins.pc)?;
    let res = plan.resources.get(r).filter(|r| r.kind == ResKind::Buffer)?;
    let word = |k: usize| own_number(res.dwords.get(k)?);
    let w1 = word(1)?;
    let at = word(0)? as u64 | ((w1 & 0xFFFF) as u64) << 32;
    (CODE_BASE..CODE_BASE + (1 << 24)).contains(&at).then_some([(at - CODE_BASE) as u32, w1, word(2)?, word(3)?])
}

/// A word of the program's own bytes.
fn own_word(tr: &mut T, i: Word) -> R<Word> {
    let (var, first, n) = tr.mem.image.ok_or("the program reads its own bytes, but they weren't set up")?;
    let u = tr.t.u32;
    let (first, last) = (tr.u(first), tr.u(n - 1));
    let i = e(tr.b.i_sub(u, None, i, first))?;
    let i = tr.glsl2(u, GLOp::UMin, i, last)?;
    let pt = tr.b.type_pointer(None, StorageClass::Private, u);
    let p = e(tr.b.access_chain(pt, None, var, [i]))?;
    e(tr.b.load(u, None, p, None, []))
}

/// Words a plain load or store of this number moves (12 to 15, 28 to 31: one, two, four, three).
fn plain_words(op: u16) -> u32 {
    [1, 2, 4, 3][op as usize & 3]
}

pub fn buffer(tr: &mut T, ins: &Inst) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    if ins.buf_lds() || ins.buf_tfe() || ins.buf_addr64() {
        return Err(format!("{:#x}: {} with lds, tfe or addr64", ins.pc, ins.name()));
    }
    let typed = ins.enc == Enc::Mtbuf;
    let op = ins.op;
    if !typed && matches!(op, 112 | 113) {
        return Ok(()); // (cache writes: the engine's waits order memory)
    }
    let vd = ins.mem_vdata() as u32;
    let mut vreg = ins.mem_vaddr() as u32;
    let index = if ins.buf_idxen() {
        vreg += 1;
        Some(tr.vreg(vreg - 1)?)
    } else {
        None
    };
    let moved = if ins.buf_offen() { Some(tr.vreg(vreg)?) } else { None };
    let so = tr.operand(ins, ins.buf_soffset())?;
    // Bytes from the element's beginning.
    let mut off = tr.u(ins.buf_offset());
    if so != tr.u(0) {
        off = e(tr.b.i_add(u, None, off, so))?;
    }
    if let Some(m) = moved {
        off = e(tr.b.i_add(u, None, off, m))?;
    }
    if let Some(own) = own_constants(tr.plan, ins) {
        return own_buffer(tr, ins, own, index, off, vd, typed);
    }
    let sh = sharp(tr, ins.mem_srsrc() as u32)?;
    let mut at = off;
    let inside = match index {
        // (An index names an element: inside while it is one of them. Without a stride there are no elements, all indices name
        // the same bytes, and the count is of bytes: so a mesh reads one value for a stream it lacks.)
        Some(i) => {
            let m = e(tr.b.i_mul(u, None, i, sh.stride))?;
            let by_element = e(tr.b.u_less_than(bt, None, i, sh.records))?;
            let by_byte = e(tr.b.u_less_than(bt, None, at, sh.records))?;
            at = e(tr.b.i_add(u, None, at, m))?;
            let z = tr.u(0);
            let plain = e(tr.b.i_equal(bt, None, sh.stride, z))?;
            e(tr.b.select(bt, None, plain, by_byte, by_element))?
        }
        None => {
            let n = extent(tr, &sh)?;
            e(tr.b.u_less_than(bt, None, at, n))?
        }
    };
    let go = if tr.all_active() {
        inside
    } else {
        let act = tr.active()?;
        e(tr.b.logical_and(bt, None, act, inside))?
    };
    let place = offset(tr, sh.base, at)?;
    let go = if trusted(tr, ins) {
        go
    } else {
        let c = shown(tr, place)?;
        e(tr.b.logical_and(bt, None, go, c))?
    };
    if op <= 3 || matches!(op, 8..=15) {
        // Elsewhere: a spot of zeros.
        let spot = global(tr, ROW_ZEROS)?;
        let spot = row64(tr, spot)?;
        let from = e(tr.b.select(tr.t.u64, None, go, place, spot))?;
        if op <= 3 {
            let (format, f) = if typed { (tr.u((ins.mtbuf_dfmt() << 15) | (ins.mtbuf_nfmt() << 12) | 0xFAC), tr.mem.decode_fixed) } else { (specialized(tr, ins, sh.format)?, tr.mem.decode) };
            let v = fetch(tr, from, format, f.ok_or("the format reader is missing")?)?;
            for k in 0..=op as u32 {
                let x = e(tr.b.composite_extract(u, None, v, [k]))?;
                tr.set_vreg(vd + k, x)?;
            }
            return Ok(());
        }
        if op <= 11 {
            // Bytes and shorts: their word, and their shift in it.
            let shift = byte_shift(tr, sh.low, at)?;
            let mask = k64(tr, !3);
            let word = e(tr.b.bitwise_and(tr.t.u64, None, from, mask))?;
            let v = load(tr, word, 0, 1, true)?[0];
            let w = tr.u(if op <= 9 { 8 } else { 16 });
            let x = if op == 9 || op == 11 { e(tr.b.bit_field_s_extract(u, None, v, shift, w))? } else { e(tr.b.bit_field_u_extract(u, None, v, shift, w))? };
            return tr.set_vreg(vd, x);
        }
        for (k, v) in load(tr, from, 0, plain_words(op), true)?.into_iter().enumerate() {
            tr.set_vreg(vd + k as u32, v)?;
        }
        return super::moves::read(tr, ins, index, go);
    }
    if !matches!(op, 4..=7 | 24 | 26 | 28..=31 | 48..=51 | 53..=59) {
        return Err(format!("{:#x}: {}", ins.pc, ins.name()));
    }
    tr.mem.writes = true;
    super::lanes::guarded(tr, go, &mut |tr| {
        match op {
            4..=7 => {
                let format = if typed { tr.u((ins.mtbuf_dfmt() << 15) | (ins.mtbuf_nfmt() << 12)) } else { sh.format };
                store_formatted(tr, place, vd, (op & 3) as u32 + 1, format)
            }
            24 | 26 => {
                let shift = byte_shift(tr, sh.low, at)?;
                let mask = k64(tr, !3);
                let word = e(tr.b.bitwise_and(tr.t.u64, None, place, mask))?;
                let p = word_ptr(tr, word, 0)?;
                let km = tr.u(if op == 24 { 0xFF } else { 0xFFFF });
                let v = tr.vreg(vd)?;
                let v = e(tr.b.bitwise_and(u, None, v, km))?;
                let v = e(tr.b.shift_left_logical(u, None, v, shift))?;
                let mask = e(tr.b.shift_left_logical(u, None, km, shift))?;
                let keep = e(tr.b.not(u, None, mask))?;
                let (scope, sem) = (tr.u(spirv::Scope::Device as u32), tr.u(0));
                e(tr.b.atomic_and(u, None, p, scope, sem, keep))?;
                e(tr.b.atomic_or(u, None, p, scope, sem, v))?;
                Ok(())
            }
            28..=31 => {
                for k in 0..plain_words(op) {
                    let p = word_ptr(tr, place, k)?;
                    let v = tr.vreg(vd + k)?;
                    store(tr, p, v)?;
                }
                super::moves::written(tr, ins, vd, index)
            }
            _ => {
                let p = word_ptr(tr, place, 0)?;
                let v = tr.vreg(vd)?;
                let (s, z) = (tr.u(spirv::Scope::Device as u32), tr.u(0));
                let old = match op {
                    48 => e(tr.b.atomic_exchange(u, None, p, s, z, v))?,
                    49 => {
                        let cmp = tr.vreg(vd + 1)?;
                        e(tr.b.atomic_compare_exchange(u, None, p, s, z, z, v, cmp))?
                    }
                    50 => e(tr.b.atomic_i_add(u, None, p, s, z, v))?,
                    51 => e(tr.b.atomic_i_sub(u, None, p, s, z, v))?,
                    53 => e(tr.b.atomic_s_min(u, None, p, s, z, v))?,
                    54 => e(tr.b.atomic_u_min(u, None, p, s, z, v))?,
                    55 => e(tr.b.atomic_s_max(u, None, p, s, z, v))?,
                    56 => e(tr.b.atomic_u_max(u, None, p, s, z, v))?,
                    57 => e(tr.b.atomic_and(u, None, p, s, z, v))?,
                    58 => e(tr.b.atomic_or(u, None, p, s, z, v))?,
                    _ => e(tr.b.atomic_xor(u, None, p, s, z, v))?,
                };
                if ins.buf_glc() {
                    tr.set_vreg_raw(vd, old)?;
                }
                Ok(())
            }
        }
    })
}

/// The shift of a byte or short in its word.
fn byte_shift(tr: &mut T, low: Word, at: Word) -> R<Word> {
    let u = tr.t.u32;
    let k3 = tr.u(3);
    let a = e(tr.b.i_add(u, None, low, at))?;
    let byte = e(tr.b.bitwise_and(u, None, a, k3))?;
    e(tr.b.shift_left_logical(u, None, byte, k3))
}

/// A load from the program's own constants.
fn own_buffer(tr: &mut T, ins: &Inst, [at, w1, w2, w3]: [u32; 4], index: Option<Word>, off: Word, vd: u32, typed: bool) -> R<()> {
    let u = tr.t.u32;
    let k = tr.u(at);
    let mut a = e(tr.b.i_add(u, None, off, k))?;
    let stride = (w1 >> 16) & 0x3FFF;
    // (An index counts elements, without one the count is of bytes: as in `buffer`.)
    let (which, n) = match index {
        Some(i) if stride != 0 => {
            let s = tr.u(stride);
            let m = e(tr.b.i_mul(u, None, i, s))?;
            a = e(tr.b.i_add(u, None, a, m))?;
            (i, w2)
        }
        _ => (off, w2.saturating_mul(stride.max(1))),
    };
    let n = tr.u(n);
    let inside = Some(e(tr.b.u_less_than(tr.t.bool_, None, which, n))?);
    let two = tr.u(2);
    let first = e(tr.b.shift_right_logical(u, None, a, two))?;
    let (dfmt, nfmt, sel) = if typed { (ins.mtbuf_dfmt(), ins.mtbuf_nfmt(), 0xFAC) } else { ((w3 >> 15) & 15, (w3 >> 12) & 7, w3 & 0xFFF) };
    let formatted = ins.op <= 3;
    let (n, has) = match ins.op {
        0..=3 => (
            ins.op as u32 + 1,
            match dfmt {
                4 => 1,
                11 => 2,
                13 => 3,
                14 => 4,
                _ => return Err(format!("{:#x}: the program's own constants in format {dfmt}/{nfmt}", ins.pc)),
            },
        ),
        12..=15 => (plain_words(ins.op), plain_words(ins.op)),
        _ => return Err(format!("{:#x}: {} of the program's own constants", ins.pc, ins.name())),
    };
    let one = tr.u(if nfmt == 4 || nfmt == 5 { 1 } else { 1.0f32.to_bits() });
    let zero = tr.u(0);
    let mut v = Vec::new();
    for k in 0..4 {
        v.push(if k < has {
            let kk = tr.u(k);
            let i = e(tr.b.i_add(u, None, first, kk))?;
            own_word(tr, i)?
        } else if k == 3 {
            one
        } else {
            zero
        });
    }
    for k in 0..n {
        let x = if !formatted {
            v[k as usize]
        } else {
            match (sel >> (3 * k)) & 7 {
                0 => zero,
                1 => one,
                s => v[(s & 3) as usize],
            }
        };
        let x = match inside {
            Some(c) => e(tr.b.select(u, None, c, x, zero))?,
            None => x,
        };
        tr.set_vreg(vd + k, x)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Formats, as the V# names them while running

/// A constant table in the program.
fn table(tr: &mut T, element: Word, rows: Vec<Word>) -> Word {
    let n = tr.u(rows.len() as u32);
    let arr = tr.b.type_array(element, n);
    let c = tr.b.constant_composite(arr, rows);
    let pt = tr.b.type_pointer(None, StorageClass::Private, arr);
    let id = tr.b.id();
    tr.b.module_mut().types_global_values.push(Instruction::new(spirv::Op::Variable, Some(pt), Some(id), vec![Operand::StorageClass(StorageClass::Private), Operand::IdRef(c)]));
    id
}

/// What the program needs beside its entry point: the reader of formatted elements, its own bytes.
pub fn functions(tr: &mut T, code: &[Inst]) -> R<()> {
    // (Of its own bytes: from its first table on.)
    if let Some(first) = code.iter().filter(|i| matches!(i.enc, Enc::Mubuf | Enc::Smrd | Enc::Mtbuf)).filter_map(|i| own_constants(tr.plan, i)).map(|own| own[0] / 4).min() {
        let words: Vec<Word> = tr.program.image.get(first as usize..).filter(|w| !w.is_empty()).ok_or("a table beyond the program's own bytes")?.iter().map(|&w| tr.u(w)).collect();
        let n = words.len() as u32;
        tr.mem.image = Some((table(tr, tr.t.u32, words), first, n));
    }
    // (Formatted loads: see `fetch`. Called only in compute programs with `Options::formats_called_from` such loads or more: there
    // the driver made each copy of the decoding (the fur's placement: 34 to 40 loads, 0.8 to 1.4 s to make a pipeline instead of 0.27
    // to 0.47 s). A call costs the card a little at every load: at the plain some 1,600 dispatches a frame are mostly particles'
    // programs with one such load. A vertex program decodes for every vertex: copied too.)
    let loads = code.iter().filter(|i| i.enc == Enc::Mubuf && i.op <= 3).count() as u32;
    if loads > 0 {
        let from = tr.options.formats_called_from;
        let called = tr.spec.stage == Stage::Compute && from > 0 && loads >= from;
        let control = if called { spirv::FunctionControl::DONT_INLINE } else { spirv::FunctionControl::INLINE };
        tr.mem.decode = Some(decoder(tr, control)?);
    }
    if code.iter().any(|i| i.enc == Enc::Mtbuf && i.op <= 3) {
        tr.mem.decode_fixed = Some(decoder(tr, spirv::FunctionControl::INLINE)?);
    }
    // (One writer for all of a program's formatted stores: see `storer`.)
    if code.iter().any(|i| matches!(i.enc, Enc::Mubuf | Enc::Mtbuf) && (4..=7).contains(&i.op)) {
        tr.mem.store = Some(storer(tr)?);
    }
    Ok(())
}

/// Data formats by their number: the place of each channel in the element's first or second word (shift, then width). Those
/// with channels of 32 bits (4, 11, 13, 14) are read as they are.
const CHANNELS: [[(u32, u32); 4]; 16] = [
    [(0, 0); 4],
    [(0, 8), (0, 0), (0, 0), (0, 0)],
    [(0, 16), (0, 0), (0, 0), (0, 0)],
    [(0, 8), (8, 8), (0, 0), (0, 0)],
    [(0, 0); 4],
    [(0, 16), (16, 16), (0, 0), (0, 0)],
    [(0, 11), (11, 11), (22, 10), (0, 0)],
    [(0, 10), (10, 11), (21, 11), (0, 0)],
    [(0, 2), (2, 10), (12, 10), (22, 10)],
    [(0, 10), (10, 10), (20, 10), (30, 2)],
    [(0, 8), (8, 8), (16, 8), (24, 8)],
    [(0, 0); 4],
    [(0, 16), (16, 16), (0, 16), (16, 16)],
    [(0, 0); 4],
    [(0, 0); 4],
    [(0, 0); 4],
];

fn bits(tr: &mut T, v: Word, lo: u32, n: u32) -> R<Word> {
    let (a, b) = (tr.u(lo), tr.u(n));
    e(tr.b.bit_field_u_extract(tr.t.u32, None, v, a, b))
}
fn is(tr: &mut T, v: Word, k: u32) -> R<Word> {
    let kk = tr.u(k);
    e(tr.b.i_equal(tr.t.bool_, None, v, kk))
}
fn or(tr: &mut T, a: Word, b: Word) -> R<Word> {
    e(tr.b.logical_or(tr.t.bool_, None, a, b))
}
fn pick(tr: &mut T, c: Word, a: Word, b: Word) -> R<Word> {
    e(tr.b.select(tr.t.u32, None, c, a, b))
}
/// 2^w - 1 and 2^(w-1) - 1, as whole numbers.
fn largest(tr: &mut T, w: Word) -> R<(Word, Word)> {
    let u = tr.t.u32;
    let o = tr.u(1);
    let full = e(tr.b.shift_left_logical(u, None, o, w))?;
    let full = e(tr.b.i_sub(u, None, full, o))?;
    Ok((full, e(tr.b.shift_right_logical(u, None, full, o))?))
}

/// The element at `at` as four register values, by the format `w3` names (the V#'s last word: data format, number format and
/// channel order): its words read here, where the driver can begin the reads together, decoded by `f` (`decoder`). Written out at
/// each load, the decoding made a fur program of 31 such loads (1,101 words, a88a90d78dbc369c) take NVIDIA 2.4 to 7 s to make, the
/// PC busy; called (in compute programs), 0.33 to 0.40 s.
fn fetch(tr: &mut T, at: Word, w3: Word, f: Word) -> R<Word> {
    let (u, u64t, v4u) = (tr.t.u32, tr.t.u64, tr.t.v4u);
    let dfmt = bits(tr, w3, 15, 4)?;
    let (is4, is11, is12, is13, is14) = (is(tr, dfmt, 4)?, is(tr, dfmt, 11)?, is(tr, dfmt, 12)?, is(tr, dfmt, 13)?, is(tr, dfmt, 14)?);
    let three = or(tr, is13, is14)?;
    let two = or(tr, is11, three)?;
    let wide = or(tr, is4, two)?;
    // Channels of 32 bits are read from `at` as they are; packed ones from the word that holds it (and for 16:16:16:16 the next).
    // A word the element doesn't have is read from the first again (and dropped), so nothing beyond the element is read.
    let mask = k64(tr, !3);
    let word = e(tr.b.bitwise_and(u64t, None, at, mask))?;
    let base = e(tr.b.select(u64t, None, wide, at, word))?;
    let second = or(tr, two, is12)?;
    let mut w = vec![load(tr, base, 0, 1, true)?[0]];
    for (k, has) in [(1u64, second), (2, three), (3, is14)] {
        let (by, z) = (k64(tr, 4 * k), k64(tr, 0));
        let by = e(tr.b.select(u64t, None, has, by, z))?;
        let p = e(tr.b.i_add(u64t, None, base, by))?;
        w.push(load(tr, p, 0, 1, true)?[0]);
    }
    let words = e(tr.b.composite_construct(v4u, None, w))?;
    let low = e(tr.b.u_convert(u, None, at))?;
    let k3 = tr.u(3);
    let byte = e(tr.b.bitwise_and(u, None, low, k3))?;
    e(tr.b.function_call(v4u, None, f, [words, byte, w3]))
}

/// uvec4 decode(uvec4 words, uint byte, uint format): an element's first four words (`fetch`) as four register values, by the V#'s
/// data format, number format and channel order; `byte`: where in the first word a packed element begins.
fn decoder(tr: &mut T, control: spirv::FunctionControl) -> R<Word> {
    let (u, f, i, bt, v4u) = (tr.t.u32, tr.t.f32, tr.t.i32, tr.t.bool_, tr.t.v4u);
    let ft = tr.b.type_function(v4u, [v4u, u, u]);
    let id = e(tr.b.begin_function(v4u, None, control, ft))?;
    let words = e(tr.b.function_parameter(v4u))?;
    let byte = e(tr.b.function_parameter(u))?;
    let w3 = e(tr.b.function_parameter(u))?;
    e(tr.b.begin_block(None))?;
    let w: Vec<Word> = (0..4).map(|k| e(tr.b.composite_extract(u, None, words, [k]))).collect::<R<_>>()?;
    let dfmt = bits(tr, w3, 15, 4)?;
    let nfmt = bits(tr, w3, 12, 3)?;
    let (one_f, one_i, zero) = (tr.u(1.0f32.to_bits()), tr.u(1), tr.u(0));
    let (uint, sint) = (is(tr, nfmt, 4)?, is(tr, nfmt, 5)?);
    let whole = or(tr, uint, sint)?;
    let one = pick(tr, whole, one_i, one_f)?;
    let (is4, is11, is12, is13, is14) = (is(tr, dfmt, 4)?, is(tr, dfmt, 11)?, is(tr, dfmt, 12)?, is(tr, dfmt, 13)?, is(tr, dfmt, 14)?);
    let three = or(tr, is13, is14)?;
    let two = or(tr, is11, three)?;
    let wide = or(tr, is4, two)?;
    let (b_wide, b_packed, b_end) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(b_end, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(wide, b_wide, b_packed, []))?;
    // Channels of 32 bits, as they are.
    e(tr.b.begin_block(Some(b_wide)))?;
    let mut v = vec![w[0]];
    for (k, has) in [(1usize, two), (2, three), (3, is14)] {
        v.push(pick(tr, has, w[k], if k == 3 { one } else { zero })?);
    }
    let wide_v = e(tr.b.composite_construct(v4u, None, v))?;
    ok(tr.b.branch(b_end))?;
    // Packed channels.
    e(tr.b.begin_block(Some(b_packed)))?;
    let k3 = tr.u(3);
    let shift = e(tr.b.shift_left_logical(u, None, byte, k3))?;
    let first = e(tr.b.shift_right_logical(u, None, w[0], shift))?;
    let second = w[1];
    // (Where each channel lies, two channels in a word, chosen by the format: no table, see below.)
    let two = |r: &[(u32, u32); 4], k: usize| r[k].0 | r[k].1 << 8 | r[k + 1].0 << 16 | r[k + 1].1 << 24;
    let known: Vec<(u32, u32, u32)> = CHANNELS.iter().enumerate().filter(|(_, r)| r[0].1 != 0).map(|(d, r)| (d as u32, two(r, 0), two(r, 2))).collect();
    let mut row = [tr.u(0), tr.u(0)];
    for (d, a, b) in known {
        let c = is(tr, dfmt, d)?;
        for (k, v) in [a, b].into_iter().enumerate() {
            let v = tr.u(v);
            row[k] = pick(tr, c, v, row[k])?;
        }
    }
    let (unorm, snorm, uscaled, sscaled, snorm_gl) = (is(tr, nfmt, 0)?, is(tr, nfmt, 1)?, is(tr, nfmt, 2)?, is(tr, nfmt, 3)?, is(tr, nfmt, 6)?);
    let snorm = or(tr, snorm, snorm_gl)?;
    let mut packed = Vec::new();
    for c in 0..4u32 {
        let (d, at) = (row[c as usize / 2], c % 2 * 16);
        let (off, wid) = (bits(tr, d, at, 8)?, bits(tr, d, at + 8, 8)?);
        let w = if c >= 2 { pick(tr, is12, second, first)? } else { first };
        let raw = e(tr.b.bit_field_u_extract(u, None, w, off, wid))?;
        let ext = e(tr.b.bit_field_s_extract(u, None, w, off, wid))?;
        let ext_i = e(tr.b.bitcast(i, None, ext))?;
        let rf = e(tr.b.convert_u_to_f(f, None, raw))?;
        let sf = e(tr.b.convert_s_to_f(f, None, ext_i))?;
        // unorm: raw / (2^w - 1); snorm: raw / (2^(w-1) - 1), not below -1.
        // (Multiplied with a share, not divided: the driver divides by a number it knows beforehand in another way than by one it doesn't, and a vertex must
        // come out the same to the last bit whether its format is a constant of the pipeline's or read while running: later passes draw where the depth is
        // equal. Chosen by the width, not looked up: with a table of them NVIDIA's driver had every lane write the table into memory first, and skinning took
        // 190 us instead of 70, 2026-12-24.)
        let share = |w: u32| if w == 0 { 0.0 } else { (1.0 / ((1u32 << w) - 1) as f64) as f32 };
        let (mut full, mut half) = (tr.f(share(16)), tr.f(share(15)));
        for w in [2u32, 8, 10, 11] {
            let c = is(tr, wid, w)?;
            let (a, b) = (tr.f(share(w)), tr.f(share(w - 1)));
            full = e(tr.b.select(f, None, c, a, full))?;
            half = e(tr.b.select(f, None, c, b, half))?;
        }
        let un = e(tr.b.f_mul(f, None, rf, full))?;
        let sn = e(tr.b.f_mul(f, None, sf, half))?;
        let m1 = tr.f(-1.0);
        let sn = tr.glsl2(f, GLOp::NMax, sn, m1)?;
        // float: 16 bits, or 11 and 10 without a sign (the same exponent: shifted up to a half's place).
        let (is16, is_11) = (is(tr, wid, 16)?, is(tr, wid, 11)?);
        let (k4, k5) = (tr.u(4), tr.u(5));
        let up = pick(tr, is_11, k4, k5)?;
        let small = e(tr.b.shift_left_logical(u, None, raw, up))?;
        let h = pick(tr, is16, raw, small)?;
        let fl = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, h)?;
        let fl = e(tr.b.composite_extract(f, None, fl, [0]))?;
        let mut v = e(tr.b.bitcast(u, None, fl))?;
        for (c, x) in [(unorm, un), (snorm, sn), (uscaled, rf), (sscaled, sf)] {
            let xu = e(tr.b.bitcast(u, None, x))?;
            v = pick(tr, c, xu, v)?;
        }
        v = pick(tr, uint, raw, v)?;
        v = pick(tr, sint, ext, v)?;
        let none = is(tr, wid, 0)?;
        packed.push(pick(tr, none, if c == 3 { one } else { zero }, v)?);
    }
    let packed_v = e(tr.b.composite_construct(v4u, None, packed))?;
    ok(tr.b.branch(b_end))?;
    e(tr.b.begin_block(Some(b_end)))?;
    let v = e(tr.b.phi(v4u, None, [(wide_v, b_wide), (packed_v, b_packed)]))?;
    // The channel order: 0 and 1 are constants, 4 to 7 the channels. (Format 0: nothing there, all zero.)
    let none = is(tr, dfmt, 0)?;
    let mut out = Vec::new();
    for c in 0..4 {
        let s = bits(tr, w3, 3 * c, 3)?;
        let x = e(tr.b.bitwise_and(u, None, s, k3))?;
        let x = e(tr.b.vector_extract_dynamic(u, None, v, x))?;
        let (z, o) = (is(tr, s, 0)?, is(tr, s, 1)?);
        let x = pick(tr, o, one, x)?;
        let z = e(tr.b.logical_or(bt, None, z, none))?;
        out.push(pick(tr, z, zero, x)?);
    }
    let r = e(tr.b.composite_construct(v4u, None, out))?;
    ok(tr.b.ret_value(r))?;
    ok(tr.b.end_function())?;
    Ok(id)
}

/// Stores `n` registers from `vd` on as an element in the format the V# names while running (by the program's writer).
fn store_formatted(tr: &mut T, at: Word, vd: u32, n: u32, w3: Word) -> R<()> {
    let v: Vec<Word> = (0..4).map(|k| if k < n { tr.vreg(vd + k) } else { Ok(tr.u(0)) }).collect::<R<_>>()?;
    let v = e(tr.b.composite_construct(tr.t.v4u, None, v))?;
    let f = tr.mem.store.ok_or("the format writer is missing")?;
    let (void, n) = (tr.b.type_void(), tr.u(n));
    e(tr.b.function_call(void, None, f, [at, v, n, w3]))?;
    Ok(())
}

/// void store(uint64 at, uvec4 v, uint n, uint format): the first `n` of `v` as an element at `at`, in the V#'s data format and
/// number format (the values `n` leaves out are zeros). A function of its own that the driver is asked not to copy into each store:
/// written out at each, a program of 324 formatted stores (3,535 words, 0xb630baf0ebe3fc68, every frame) took NVIDIA 7 to 23 s to
/// make; copied in by the driver, 11 s; with the channels of 32 bits written out at each store and the rest called, 3.2 s; called,
/// 0.6 s. (A call costs some cycles; that program makes a few hundred a lane at most, 1,454 groups a frame at the plain.)
fn storer(tr: &mut T) -> R<Word> {
    let (u, f, bt, u64t, v4u) = (tr.t.u32, tr.t.f32, tr.t.bool_, tr.t.u64, tr.t.v4u);
    let void = tr.b.type_void();
    let ft = tr.b.type_function(void, [u64t, v4u, u, u]);
    let id = e(tr.b.begin_function(void, None, spirv::FunctionControl::DONT_INLINE, ft))?;
    let at = e(tr.b.function_parameter(u64t))?;
    let vv = e(tr.b.function_parameter(v4u))?;
    let n = e(tr.b.function_parameter(u))?;
    let w3 = e(tr.b.function_parameter(u))?;
    e(tr.b.begin_block(None))?;
    let v: Vec<Word> = (0..4).map(|k| e(tr.b.composite_extract(u, None, vv, [k]))).collect::<R<_>>()?;
    let dfmt = bits(tr, w3, 15, 4)?;
    let nfmt = bits(tr, w3, 12, 3)?;
    // Channels of 32 bits: as many as both the element and the instruction have.
    let (is4, is11, is13, is14) = (is(tr, dfmt, 4)?, is(tr, dfmt, 11)?, is(tr, dfmt, 13)?, is(tr, dfmt, 14)?);
    let three = or(tr, is13, is14)?;
    let two = or(tr, is11, three)?;
    let wide = or(tr, is4, two)?;
    super::lanes::guarded(tr, wide, &mut |tr| {
        let p = word_ptr(tr, at, 0)?;
        store(tr, p, v[0])?;
        for (k, has) in [(1, two), (2, three), (3, is14)] {
            let kk = tr.u(k);
            let given = e(tr.b.u_less_than(bt, None, kk, n))?;
            let go = e(tr.b.logical_and(bt, None, has, given))?;
            super::lanes::guarded(tr, go, &mut |tr| {
                let p = word_ptr(tr, at, k)?;
                store(tr, p, v[k as usize])
            })?;
        }
        Ok(())
    })?;
    // Packed ones: of whole words (16:16, 10:11:11 both ways, 10:10:10:2 both ways, 8:8:8:8, 16:16:16:16), or of one or two
    // bytes (8, 16, 8:8), which change only their part of a word.
    let packed = e(tr.b.logical_not(bt, None, wide))?;
    super::lanes::guarded(tr, packed, &mut |tr| {
        let is12 = is(tr, dfmt, 12)?;
        let fl = is(tr, nfmt, 7)?;
        let (whole_u, whole_s) = (is(tr, nfmt, 4)?, is(tr, nfmt, 5)?);
        let whole = or(tr, whole_u, whole_s)?;
        let snorm = is(tr, nfmt, 1)?;
        let (zero, lo, hi, m1) = (tr.u(0), tr.f(0.0), tr.f(1.0), tr.f(-1.0));
        let mut words = [zero, zero];
        for c in 0..4usize {
            // This channel's place, by the format.
            let mut place = zero;
            for d in [1usize, 2, 3, 5, 6, 7, 8, 9, 10, 12] {
                let (o, w) = CHANNELS[d][c];
                let k = tr.u(o | w << 8);
                let c = is(tr, dfmt, d as u32)?;
                place = pick(tr, c, k, place)?;
            }
            let (off, wid) = (bits(tr, place, 0, 8)?, bits(tr, place, 8, 8)?);
            let x = e(tr.b.bitcast(f, None, v[c]))?;
            let (full, half) = largest(tr, wid)?;
            let (ff, hf) = (e(tr.b.convert_u_to_f(f, None, full))?, e(tr.b.convert_u_to_f(f, None, half))?);
            let un = tr.glsl3(f, GLOp::NClamp, x, lo, hi)?;
            let un = e(tr.b.f_mul(f, None, un, ff))?;
            let un = tr.glsl1(f, GLOp::RoundEven, un)?;
            let un = e(tr.b.convert_f_to_u(u, None, un))?;
            let sn = tr.glsl3(f, GLOp::NClamp, x, m1, hi)?;
            let sn = e(tr.b.f_mul(f, None, sn, hf))?;
            let sn = tr.glsl1(f, GLOp::RoundEven, sn)?;
            let sn = e(tr.b.convert_f_to_s(tr.t.i32, None, sn))?;
            let sn = e(tr.b.bitcast(u, None, sn))?;
            // float: a half; for 11 and 10 bits its upper bits, negative values zero.
            let pair = e(tr.b.composite_construct(tr.t.v2f, None, [x, lo]))?;
            let half_v = tr.glsl1(u, GLOp::PackHalf2x16, pair)?;
            let (is16, is_11) = (is(tr, wid, 16)?, is(tr, wid, 11)?);
            let (k4, k5) = (tr.u(4), tr.u(5));
            let down = pick(tr, is_11, k4, k5)?;
            let small = e(tr.b.shift_right_logical(u, None, half_v, down))?;
            let sign = bits(tr, half_v, 15, 1)?;
            let pos = is(tr, sign, 0)?;
            let small = pick(tr, pos, small, zero)?;
            let h = pick(tr, is16, half_v, small)?;
            let mut r = un;
            for (c, x) in [(snorm, sn), (fl, h), (whole, v[c])] {
                r = pick(tr, c, x, r)?;
            }
            let r = e(tr.b.bitwise_and(u, None, r, full))?;
            let r = e(tr.b.shift_left_logical(u, None, r, off))?;
            let (first, second) = if c < 2 { (r, zero) } else { (pick(tr, is12, zero, r)?, pick(tr, is12, r, zero)?) };
            words[0] = e(tr.b.bitwise_or(u, None, words[0], first))?;
            words[1] = e(tr.b.bitwise_or(u, None, words[1], second))?;
        }
        let (is1, is2, is3) = (is(tr, dfmt, 1)?, is(tr, dfmt, 2)?, is(tr, dfmt, 3)?);
        let two_bytes = or(tr, is2, is3)?;
        let small = or(tr, is1, two_bytes)?;
        let large = e(tr.b.logical_not(bt, None, small))?;
        super::lanes::guarded(tr, large, &mut |tr| {
            let p = word_ptr(tr, at, 0)?;
            store(tr, p, words[0])
        })?;
        super::lanes::guarded(tr, is12, &mut |tr| {
            let p = word_ptr(tr, at, 1)?;
            store(tr, p, words[1])
        })?;
        super::lanes::guarded(tr, small, &mut |tr| {
            let mask = k64(tr, !3);
            let word = e(tr.b.bitwise_and(tr.t.u64, None, at, mask))?;
            let low = e(tr.b.u_convert(u, None, at))?;
            let k3 = tr.u(3);
            let byte = e(tr.b.bitwise_and(u, None, low, k3))?;
            let shift = e(tr.b.shift_left_logical(u, None, byte, k3))?;
            let (k16, k8) = (tr.u(0xFFFF), tr.u(0xFF));
            let part = pick(tr, two_bytes, k16, k8)?;
            let part = e(tr.b.shift_left_logical(u, None, part, shift))?;
            let keep = e(tr.b.not(u, None, part))?;
            let v = e(tr.b.shift_left_logical(u, None, words[0], shift))?;
            let p = word_ptr(tr, word, 0)?;
            let (scope, sem) = (tr.u(spirv::Scope::Device as u32), tr.u(0));
            e(tr.b.atomic_and(u, None, p, scope, sem, keep))?;
            e(tr.b.atomic_or(u, None, p, scope, sem, v))?;
            Ok(())
        })
    })?;
    ok(tr.b.ret())?;
    ok(tr.b.end_function())?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table behind the code, found by the program's own address: what most of the console's programs with constants do.
    #[test]
    fn a_programs_own_table_is_found() {
        let sop1 = |op: u32, d: u32, s: u32| 0xBE80_0000 | d << 16 | op << 8 | s;
        let sop2 = |op: u32, d: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | d << 16 | b << 8 | a;
        // s_getpc_b64 s0; s_add_u32 s0, 0x20, s0; s_addc_u32 s1, 0, s1; s_mov_b32 s2, 20; s_mov_b32 s3, 0x2000c004; s_buffer_load_dword s4, s[0:3], 0x4; s_endpgm; the table.
        let words = [sop1(31, 0, 0), sop2(0, 0, 255, 0), 0x20, sop2(4, 1, 128, 1), sop1(3, 2, 128 + 20), sop1(3, 3, 255), 0x2000_C004, 0xC000_0000 | 8 << 22 | 4 << 15 | 1 << 8 | 1, 0xBF81_0000];
        let code = gcn::decode_program(&words).unwrap();
        assert_eq!(code.iter().map(|i| i.name()).collect::<Vec<_>>(), ["s_getpc_b64", "s_add_u32", "s_addc_u32", "s_mov_b32", "s_mov_b32", "s_buffer_load_dword", "s_endpgm"]);
        let plan = gcn::analysis::analyze_ex(&code, 0, CODE_BASE, true);
        assert_eq!(own_constants(&plan, &code[5]), Some([words.len() as u32 * 4, (CODE_BASE >> 32) as u32, 20, 0x2000_C004]));
    }
}
