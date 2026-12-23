//! Programs that move things (`Variant::moves`): each lane reads one from a list as the frame before left it, moves it, writes a record of it for the draws and
//! then the thing itself into the list of this frame. Beside each record they note how far it is from where the same thing was drawn a frame before, so that a
//! picture between two frames can show it a part of that way further. Where that was, they note with the thing, by its number in its list, whatever turned it
//! into a place in the world.
//!
//! The words a program finds in the user registers from `WORDS` on, which it doesn't use itself (`Moves`): 0, 1: where the notes of its list of the frame before
//! and of this one begin (in notes); 2, 3: this frame's number and the one before's; 4, 5: the card's address of the things' notes, 6, 7: of the records'. A note
//! is four words: a place (or a way), and the number of the frame it was made in.
//!
//! (The idea is another port's, its `crates/shaders/src/emit/moves.rs`, which notes a thing's own places; written anew for this translator.)

use super::memory::{global, note, user_register};
use super::{R, T, e, ok};
use crate::{Moves, ROW_ZEROS};
use gcn::analysis::{Plan, Prov, Ptr};
use gcn::{Enc, Inst};
use rspirv::spirv::{StorageClass, Word};

/// The first of the words.
pub const WORDS: u32 = 4;

/// Where a program does it: the table its lists' V#s lie in (which of its registers' pointers leads there), and the places of the three instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    pub table: u32,
    before: u32,
    record: u32,
    after: u32,
}

/// The one instruction of these kinds that reads or writes the first words of an element (by its number) of the list whose V# stands at `at`: its place, and the table.
fn one(code: &[Inst], plan: &Plan, m: &Moves, at: u32, ops: &[u16]) -> Option<(u32, u32)> {
    let slot = |i: &Inst| -> Option<(u32, u32)> {
        if i.enc != Enc::Mubuf || !i.buf_idxen() || i.buf_offen() || i.buf_offset() != 0 || i.buf_soffset() != 128 {
            return None;
        }
        let Prov::Mem(p, at) = plan.resources.get(plan.inst_res.get(&i.pc)?.0)?.dwords.first()? else { return None };
        match p {
            Ptr::Mem(q, t) if matches!(&**q, Ptr::User(0)) && m.tables.contains(t) => Some((*t, *at)),
            _ => None,
        }
    };
    let mut l = code.iter().filter(|i| ops.contains(&i.op)).filter_map(|i| Some((i.pc, slot(i)?))).filter(|x| x.1.1 == at);
    let first = l.next()?;
    l.next().is_none().then_some((first.0, first.1.0))
}

/// Whether it moves things that are drawn as models: the table their lists' V#s lie in.
pub(crate) fn models(code: &[Inst], plan: &Plan, m: &Moves) -> Option<u32> {
    let (before, record) = (one(code, plan, m, m.before, &[14, 15])?, one(code, plan, m, m.models, &[30])?);
    (before.1 == record.1).then_some(record.1)
}

/// None: it isn't such a program, or not built as they are (each instruction there once, in this order).
pub(crate) fn find(code: &[Inst], plan: &Plan, m: &Moves) -> Option<Found> {
    let one = |at: u32, ops: &[u16]| one(code, plan, m, at, ops);
    let (before, record, after) = (one(m.before, &[14, 15])?, one(m.record, &[30])?, one(m.after, &[30])?);
    (before.1 == record.1 && record.1 == after.1 && before.0 < record.0 && record.0 < after.0).then_some(Found { table: before.1, before: before.0, record: record.0, after: after.0 })
}

/// What a lane keeps: where its thing was drawn a frame before, whether that is known; where it is drawn now, whether it is.
pub(crate) struct Vars {
    found: Found,
    was: [Word; 3],
    known: Word,
    place: [Word; 3],
    drawn: Word,
}

pub(crate) fn declare(tr: &mut T, found: Found) {
    let (ty, zero) = (tr.t.fn_u32, tr.u(0));
    let mut var = |_| tr.b.variable(ty, None, StorageClass::Function, Some(zero));
    let (was, place) = (std::array::from_fn(&mut var), std::array::from_fn(&mut var));
    tr.moves = Some(Vars { found, was, known: var(0), place, drawn: var(0) });
}

fn is(tr: &mut T, var: Word) -> R<Word> {
    let (v, zero) = (e(tr.b.load(tr.t.u32, None, var, None, []))?, tr.u(0));
    e(tr.b.i_not_equal(tr.t.bool_, None, v, zero))
}

/// Behind a read of element `index`, by the lanes that `go`.
pub(crate) fn read(tr: &mut T, ins: &Inst, index: Option<Word>, go: Word) -> R<()> {
    let Some((was, known)) = tr.moves.as_ref().filter(|v| v.found.before == ins.pc).map(|v| (v.was, v.known)) else { return Ok(()) };
    let Some(index) = index else { return Ok(()) };
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let first = user_register(tr, WORDS)?;
    let none = tr.u(u32::MAX);
    let there = e(tr.b.i_not_equal(bt, None, first, none))?;
    let there = e(tr.b.logical_and(bt, None, there, go))?;
    let n = e(tr.b.i_add(u, None, first, index))?;
    let at = note(tr, WORDS + 4, n)?;
    let spot = global(tr, ROW_ZEROS)?;
    let spot = super::memory::row64(tr, spot)?;
    let at = e(tr.b.select(tr.t.u64, None, there, at, spot))?;
    let w = super::memory::words(tr, at, 4)?;
    let of = user_register(tr, WORDS + 3)?;
    let same = e(tr.b.i_equal(bt, None, w[3], of))?;
    let same = e(tr.b.logical_and(bt, None, same, there))?;
    for k in 0..3 {
        ok(tr.b.store(was[k], w[k], None, []))?;
    }
    let (one, zero) = (tr.u(1), tr.u(0));
    let v = e(tr.b.select(u, None, same, one, zero))?;
    ok(tr.b.store(known, v, None, []))
}

/// Behind a write of the words `vd` and on into element `index`, within what only the lanes at work do.
pub(crate) fn written(tr: &mut T, ins: &Inst, vd: u32, index: Option<Word>) -> R<()> {
    let Some(v) = &tr.moves else { return Ok(()) };
    let (record, after) = (v.found.record == ins.pc, v.found.after == ins.pc);
    let (was, known, place, drawn) = (v.was, v.known, v.place, v.drawn);
    let (Some(index), true) = (index, record || after) else { return Ok(()) };
    let (u, f) = (tr.t.u32, tr.t.f32);
    let (now, zero) = (user_register(tr, WORDS + 2)?, tr.u(0));
    if record {
        let there = is(tr, known)?;
        let at = note(tr, WORDS + 6, index)?;
        for k in 0..3 {
            let x = tr.vreg(vd + k)?;
            ok(tr.b.store(place[k as usize], x, None, []))?;
            let w = e(tr.b.load(u, None, was[k as usize], None, []))?;
            let (a, b) = (e(tr.b.bitcast(f, None, x))?, e(tr.b.bitcast(f, None, w))?);
            let d = e(tr.b.f_sub(f, None, a, b))?;
            let d = e(tr.b.bitcast(u, None, d))?;
            let d = e(tr.b.select(u, None, there, d, zero))?;
            super::memory::put(tr, at, k, d)?;
        }
        let one = tr.u(1);
        ok(tr.b.store(drawn, one, None, []))?;
        let s = e(tr.b.select(u, None, there, now, zero))?;
        return super::memory::put(tr, at, 3, s);
    }
    let there = is(tr, drawn)?;
    let first = user_register(tr, WORDS + 1)?;
    let n = e(tr.b.i_add(u, None, first, index))?;
    let at = note(tr, WORDS + 4, n)?;
    for k in 0..3 {
        let x = e(tr.b.load(u, None, place[k], None, []))?;
        super::memory::put(tr, at, k as u32, x)?;
    }
    let s = e(tr.b.select(u, None, there, now, zero))?;
    super::memory::put(tr, at, 3, s)
}
