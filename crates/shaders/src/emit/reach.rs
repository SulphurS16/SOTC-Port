//! What memory and which images a program touches, worked out on the processor from a dispatch's registers: the analysis knows
//! from which registers and through which tables each description comes. So steps can be told apart that have nothing to do with
//! each other.

use super::sources::{Read, pointer, value};
use gcn::analysis::{Plan, Prov, Ptr, ResKind, WINDOW_BYTES, WINDOW_DWORD3};
use gcn::{Enc, Inst};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    Read,
    /// Only added to: several such touches need no order among themselves.
    Added,
    /// Written at places nobody else writes (`slots`): neither do these.
    Appended,
    Written,
}

#[derive(Clone, Debug)]
struct Memory {
    base: [Prov; 2],
    records: Prov,
    /// Where the program reads at offsets that stand in its code: the first byte and the one after the last.
    part: Option<(u32, u32)>,
    how: How,
}

#[derive(Clone, Debug, Default)]
pub struct Reach {
    buffers: Vec<Memory>,
    /// The word of each image's T# that names it, and whether it is written.
    images: Vec<(Prov, How)>,
    /// Tables read: from where, the bytes in them.
    tables: Vec<(Ptr, u32, u32)>,
    /// Something is written in a way nobody can follow here.
    unknown: bool,
}

/// A pointer's way from the registers: `s0`, `[s0+8]` a pointer that stands 8 bytes behind that one, and so on.
fn way(p: &Ptr) -> String {
    match p {
        Ptr::User(i) => format!("s{i}"),
        Ptr::Mem(p, at) => format!("[{}+{at:x}]", way(p)),
        Ptr::Abs(a) => format!("{a:x}"),
        Ptr::Pair(_) => "?".into(),
    }
}

impl Reach {
    /// The tables a program reads and the buffers it may read, with a draw's registers (tests): the way there, the address, the first byte
    /// read and the one after the last.
    pub fn list(&self, user: &[u32], read: &dyn Fn(u64) -> Option<u32>) -> Vec<(String, u64, u64, u64)> {
        let mut l = vec![];
        for (p, from, to) in &self.tables {
            if let Some(a) = pointer(p, user, read) {
                l.push((way(p), a, *from as u64, *to as u64));
            }
        }
        for b in &self.buffers {
            let (Some(lo), Some(hi), Some(n)) = (value(&b.base[0], user, read), value(&b.base[1], user, read), value(&b.records, user, read)) else { continue };
            let from = match &b.base[0] {
                Prov::Mem(p, at) => format!("V{}+{at:x}", way(p)),
                Prov::User(i) => format!("Vs{i}"),
                _ => "V?".into(),
            };
            let (a, stride) = (lo as u64 | ((hi & 0xFFF) as u64) << 32, (hi >> 16 & 0x3FFF).max(1) as u64);
            let (first, last) = b.part.map_or((0, stride * n as u64), |p| (p.0 as u64, p.1 as u64));
            l.push((from, a, first, last));
        }
        l
    }
}

/// A thing a dispatch touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Touch {
    /// The game's addresses [from, to).
    Memory { from: u64, to: u64, how: How },
    /// A number in the table of images; `ANY`: it may be any.
    Image { number: u32, how: How },
}
/// The number of an image that depends on the lane.
pub const ANY: u32 = u32::MAX;

/// Some memory, nobody knows which.
const ANYWHERE: Touch = Touch::Memory { from: 0, to: u64::MAX, how: How::Read };

/// The part of a table (a window of a fixed size behind a pointer) that the instructions reading it name; None: any of it.
fn part(plan: &Plan, code: &[Inst], resource: usize) -> Option<(u32, u32)> {
    let mut p = None::<(u32, u32)>;
    for i in code.iter().filter(|i| plan.inst_res.get(&i.pc).is_some_and(|r| r.0 == resource)) {
        if i.enc != Enc::Smrd || i.op > 4 {
            return None;
        }
        let from = i.smrd_const_offset()?;
        let to = from + (4 << i.op);
        p = Some(p.map_or((from, to), |p| (p.0.min(from), p.1.max(to))));
    }
    p
}

/// Whether a buffer is only added to (buffer_atomic_add, buffer_atomic_sub).
fn added(plan: &Plan, code: &[Inst], resource: usize) -> bool {
    code.iter().filter(|i| plan.inst_res.get(&i.pc).is_some_and(|r| r.0 == resource)).all(|i| i.enc == Enc::Mubuf && matches!(i.op, 50 | 51))
}

pub(super) fn of(plan: &Plan, code: &[Inst]) -> Reach {
    let mut r = Reach { unknown: !plan.errors.is_empty(), ..Default::default() };
    let appended = super::slots::appended(plan, code);
    for (i, x) in plan.resources.iter().enumerate() {
        let how = if x.written { How::Written } else { How::Read };
        match x.kind {
            ResKind::Buffer if x.dwords.len() >= 3 => {
                // (A program's own constants, read through an address made from the program counter, are no memory of anybody's.)
                let own = |p: &Prov| matches!(p, Prov::Const(_) | Prov::PtrLo(Ptr::Abs(_), _) | Prov::PtrHi(Ptr::Abs(_), _));
                if !own(&x.dwords[0]) || !own(&x.dwords[1]) {
                    let table = x.dwords[2] == Prov::Const(WINDOW_BYTES) && x.dwords.get(3) == Some(&Prov::Const(WINDOW_DWORD3));
                    let part = if table { part(plan, code, i) } else { None };
                    let how = if x.written && added(plan, code, i) { How::Added } else if appended.contains(&i) { How::Appended } else { how };
                    r.buffers.push(Memory { base: [x.dwords[0].clone(), x.dwords[1].clone()], records: x.dwords[2].clone(), part, how });
                }
            }
            ResKind::Image if x.dwords.len() == 8 => r.images.push((x.dwords[7].clone(), how)),
            ResKind::Sampler => {}
            _ => r.unknown = true,
        }
    }
    for l in plan.loads.iter().filter(|l| !matches!(l.ptr, Ptr::Abs(_))) {
        let (from, to) = (l.offset, l.offset + l.dwords * 4);
        match r.tables.iter_mut().find(|t| t.0 == l.ptr) {
            Some(t) => (t.1, t.2) = (t.1.min(from), t.2.max(to)),
            None => r.tables.push((l.ptr.clone(), from, to)),
        }
    }
    r
}

impl Reach {
    /// What a dispatch with these registers touches, added to `out`; `read` gives a word of the game's memory. False: it writes
    /// something that can't be told.
    pub fn look(&self, user: &[u32], read: Read, out: &mut Vec<Touch>) -> bool {
        let mut all = !self.unknown;
        for (p, from, to) in &self.tables {
            out.push(match pointer(p, user, read) {
                Some(a) => Touch::Memory { from: a + *from as u64, to: a + *to as u64, how: How::Read },
                None => ANYWHERE,
            });
        }
        for b in &self.buffers {
            let w = [value(&b.base[0], user, read), value(&b.base[1], user, read), value(&b.records, user, read)];
            let [Some(lo), Some(hi), Some(records)] = w else {
                if b.how == How::Read { out.push(ANYWHERE) } else { all = false }
                continue;
            };
            // (44 bits of address; the four above say how it is cached.)
            let base = lo as u64 | ((hi & 0xFFF) as u64) << 32;
            let bytes = records as u64 * (hi >> 16 & 0x3FFF).max(1) as u64;
            if base != 0 && bytes != 0 {
                let (from, to) = b.part.map_or((0, bytes), |p| (p.0 as u64, p.1 as u64));
                out.push(Touch::Memory { from: base + from, to: base + to, how: b.how });
            }
        }
        for (n, how) in &self.images {
            match value(n, user, read) {
                Some(number) => out.push(Touch::Image { number, how: *how }),
                None if *how == How::Read => out.push(Touch::Image { number: ANY, how: How::Read }),
                None => all = false,
            }
        }
        all
    }
}

impl Reach {
    pub(crate) fn put(&self, w: &mut crate::keep::W) {
        use crate::keep::*;
        w.len(self.buffers.len());
        for m in &self.buffers {
            put_prov(w, &m.base[0]);
            put_prov(w, &m.base[1]);
            put_prov(w, &m.records);
            match m.part {
                Some((a, b)) => {
                    w.u8(1);
                    w.u32(a);
                    w.u32(b);
                }
                None => w.u8(0),
            }
            put_how(w, m.how);
        }
        w.len(self.images.len());
        for (p, h) in &self.images {
            put_prov(w, p);
            put_how(w, *h);
        }
        w.len(self.tables.len());
        for (p, a, b) in &self.tables {
            put_ptr(w, p);
            w.u32(*a);
            w.u32(*b);
        }
        w.u8(self.unknown as u8);
    }
    pub(crate) fn get(r: &mut crate::keep::R) -> Option<Reach> {
        use crate::keep::*;
        let buffers = (0..r.len()?)
            .map(|_| {
                let base = [get_prov(r, 0)?, get_prov(r, 0)?];
                let records = get_prov(r, 0)?;
                let part = if r.bool()? { Some((r.u32()?, r.u32()?)) } else { None };
                Some(Memory { base, records, part, how: get_how(r)? })
            })
            .collect::<Option<Vec<_>>>()?;
        let images = (0..r.len()?).map(|_| Some((get_prov(r, 0)?, get_how(r)?))).collect::<Option<Vec<_>>>()?;
        let tables = (0..r.len()?).map(|_| Some((get_ptr(r, 0)?, r.u32()?, r.u32()?))).collect::<Option<Vec<_>>>()?;
        Some(Reach { buffers, images, tables, unknown: r.bool()? })
    }
}
