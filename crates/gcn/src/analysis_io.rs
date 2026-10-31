//! `Plan` as bytes: the runtime keeps a session's shader analyses for later
//! sessions of the same build (`gpu::acache`). A plan that holds the
//! program's own address (`s_getpc_b64`: `Plan::inst_pc`) depends on where
//! the program lies, which moves between runs: such plans are not kept
//! (`keepable`).

use crate::analysis::{Plan, Prov, Ptr, ResKind, Resource, SOp, ScalarLoad};
use crate::translate::spec_io::{Reader, Writer};
use std::sync::Arc;

/// The layout of `encode`; records written with another are not read.
pub const PLAN_IO_VERSION: u32 = 1;

/// Deeper nesting is refused when reading (plans cap their expressions far
/// below it).
const MAX_DEPTH: u32 = 64;
/// More items in one list or map are refused when reading.
const MAX_ITEMS: usize = 1 << 16;

const SOPS: [SOp; 23] = [
    SOp::Add,
    SOp::Sub,
    SOp::Mul,
    SOp::And,
    SOp::Or,
    SOp::Xor,
    SOp::AndN2,
    SOp::OrN2,
    SOp::Nand,
    SOp::Nor,
    SOp::Xnor,
    SOp::Shl,
    SOp::Shr,
    SOp::Ashr,
    SOp::BfeU,
    SOp::BfeI,
    SOp::Bfm,
    SOp::MinI,
    SOp::MinU,
    SOp::MaxI,
    SOp::MaxU,
    SOp::Carry,
    SOp::Borrow,
];

/// Whether the plan may be kept for later runs (independent of the
/// program's address).
pub fn keepable(plan: &Plan) -> bool {
    plan.inst_pc.is_empty()
}

fn put_ptr(w: &mut Writer, p: &Ptr) {
    match p {
        Ptr::User(u) => {
            w.u8(0);
            w.u16(*u);
        }
        Ptr::Mem(p, o) => {
            w.u8(1);
            put_ptr(w, p);
            w.u32(*o);
        }
        Ptr::Abs(a) => {
            w.u8(2);
            w.u64(*a);
        }
        Ptr::Pair(ab) => {
            w.u8(3);
            put_prov(w, &ab.0);
            put_prov(w, &ab.1);
        }
    }
}

fn put_prov(w: &mut Writer, p: &Prov) {
    let ptr_off = |w: &mut Writer, tag: u8, p: &Ptr, o: u32| {
        w.u8(tag);
        put_ptr(w, p);
        w.u32(o);
    };
    match p {
        Prov::Unknown => w.u8(0),
        Prov::User(u) => {
            w.u8(1);
            w.u16(*u);
        }
        Prov::Const(c) => {
            w.u8(2);
            w.u32(*c);
        }
        Prov::Mem(p, o) => ptr_off(w, 3, p, *o),
        Prov::PtrLo(p, o) => ptr_off(w, 4, p, *o),
        Prov::PtrHi(p, o) => ptr_off(w, 5, p, *o),
        Prov::Op(op, ab) => {
            w.u8(6);
            w.u8(SOPS.iter().position(|o| o == op).unwrap_or(0) as u8);
            put_prov(w, &ab.0);
            put_prov(w, &ab.1);
        }
        Prov::DynLo(l) => {
            w.u8(7);
            put_prov(w, l);
        }
        Prov::DynHi(ab) => {
            w.u8(8);
            put_prov(w, &ab.0);
            put_prov(w, &ab.1);
        }
    }
}

fn get_ptr(r: &mut Reader, depth: u32) -> Option<Ptr> {
    if depth > MAX_DEPTH {
        return None;
    }
    Some(match r.u8()? {
        0 => Ptr::User(r.u16()?),
        1 => {
            let p = get_ptr(r, depth + 1)?;
            Ptr::Mem(Arc::new(p), r.u32()?)
        }
        2 => Ptr::Abs(r.u64()?),
        3 => {
            let a = get_prov(r, depth + 1)?;
            let b = get_prov(r, depth + 1)?;
            Ptr::Pair(Arc::new((a, b)))
        }
        _ => return None,
    })
}

fn get_prov(r: &mut Reader, depth: u32) -> Option<Prov> {
    if depth > MAX_DEPTH {
        return None;
    }
    Some(match r.u8()? {
        0 => Prov::Unknown,
        1 => Prov::User(r.u16()?),
        2 => Prov::Const(r.u32()?),
        t @ 3..=5 => {
            let p = get_ptr(r, depth + 1)?;
            let o = r.u32()?;
            match t {
                3 => Prov::Mem(p, o),
                4 => Prov::PtrLo(p, o),
                _ => Prov::PtrHi(p, o),
            }
        }
        6 => {
            let op = *SOPS.get(r.u8()? as usize)?;
            let a = get_prov(r, depth + 1)?;
            let b = get_prov(r, depth + 1)?;
            Prov::Op(op, Arc::new((a, b)))
        }
        7 => Prov::DynLo(Arc::new(get_prov(r, depth + 1)?)),
        8 => {
            let a = get_prov(r, depth + 1)?;
            let b = get_prov(r, depth + 1)?;
            Prov::DynHi(Arc::new((a, b)))
        }
        _ => return None,
    })
}

fn count(r: &mut Reader) -> Option<usize> {
    let n = r.u32()? as usize;
    (n <= MAX_ITEMS && n <= r.0.len()).then_some(n)
}

/// An index into a plan list (`u32::MAX` for none).
fn index(r: &mut Reader) -> Option<Option<usize>> {
    match r.u32()? {
        u32::MAX => Some(None),
        i => Some(Some(i as usize)),
    }
}

/// Appends `plan` (its maps in key order: the same plan, the same bytes).
pub fn encode(plan: &Plan, out: &mut Vec<u8>) {
    let mut w = Writer(out);
    w.u32(plan.resources.len() as u32);
    for res in &plan.resources {
        w.u8(match res.kind {
            ResKind::Buffer => 0,
            ResKind::Image => 1,
            ResKind::Sampler => 2,
        });
        w.u8(res.written as u8 | (res.read as u8) << 1 | (res.formatted as u8) << 2);
        w.u32(res.dwords.len() as u32);
        for d in &res.dwords {
            put_prov(&mut w, d);
        }
    }
    let mut v: Vec<_> = plan.inst_res.iter().collect();
    v.sort_unstable_by_key(|e| *e.0);
    w.u32(v.len() as u32);
    for (&pc, &(a, b)) in v {
        w.u32(pc);
        w.u32(a as u32);
        w.u32(b.map_or(u32::MAX, |b| b as u32));
    }
    w.u32(plan.loads.len() as u32);
    for l in &plan.loads {
        put_ptr(&mut w, &l.ptr);
        w.u32(l.offset);
        w.u32(l.dwords);
    }
    for m in [&plan.inst_load, &plan.inst_dyn] {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_unstable_by_key(|e| *e.0);
        w.u32(v.len() as u32);
        for (&pc, &i) in v {
            w.u32(pc);
            w.u32(i as u32);
        }
    }
    w.u32(plan.values.len() as u32);
    for p in &plan.values {
        put_prov(&mut w, p);
    }
    let mut v: Vec<_> = plan.inst_pc.iter().collect();
    v.sort_unstable_by_key(|e| *e.0);
    w.u32(v.len() as u32);
    for (&pc, &(lo, hi)) in v {
        w.u32(pc);
        w.u32(lo as u32);
        w.u32(hi as u32);
    }
    w.u32(plan.errors.len() as u32);
    for e in &plan.errors {
        w.u32(e.len() as u32);
        w.0.extend_from_slice(e.as_bytes());
    }
}

/// A plan `encode` wrote (`None`: cut short or not one).
pub fn decode(r: &mut Reader) -> Option<Plan> {
    let mut plan = Plan::default();
    for _ in 0..count(r)? {
        let kind = match r.u8()? {
            0 => ResKind::Buffer,
            1 => ResKind::Image,
            2 => ResKind::Sampler,
            _ => return None,
        };
        let flags = r.u8()?;
        let dwords = (0..count(r)?).map(|_| get_prov(r, 0)).collect::<Option<Vec<_>>>()?;
        plan.resources.push(Resource { kind, dwords, written: flags & 1 != 0, read: flags & 2 != 0, formatted: flags & 4 != 0 });
    }
    for _ in 0..count(r)? {
        let pc = r.u32()?;
        let a = index(r)??;
        let b = index(r)?;
        plan.inst_res.insert(pc, (a, b));
    }
    for _ in 0..count(r)? {
        let ptr = get_ptr(r, 0)?;
        plan.loads.push(ScalarLoad { ptr, offset: r.u32()?, dwords: r.u32()? });
    }
    for m in [&mut plan.inst_load, &mut plan.inst_dyn] {
        for _ in 0..count(r)? {
            let pc = r.u32()?;
            m.insert(pc, index(r)??);
        }
    }
    for _ in 0..count(r)? {
        plan.values.push(get_prov(r, 0)?);
    }
    for _ in 0..count(r)? {
        let pc = r.u32()?;
        let lo = index(r)??;
        plan.inst_pc.insert(pc, (lo, index(r)??));
    }
    for _ in 0..count(r)? {
        let n = count(r)?;
        plan.errors.push(String::from_utf8(r.bytes(n)?.to_vec()).ok()?);
    }
    Some(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(a: &Plan, b: &Plan) -> bool {
        let sorted = |m: &crate::DetMap<u32, usize>| {
            let mut v: Vec<_> = m.iter().map(|(&k, &v)| (k, v)).collect();
            v.sort_unstable();
            v
        };
        let mut ra: Vec<_> = a.inst_res.iter().map(|(&k, &v)| (k, v)).collect();
        let mut rb: Vec<_> = b.inst_res.iter().map(|(&k, &v)| (k, v)).collect();
        ra.sort_unstable();
        rb.sort_unstable();
        let mut pa: Vec<_> = a.inst_pc.iter().map(|(&k, &v)| (k, v)).collect();
        let mut pb: Vec<_> = b.inst_pc.iter().map(|(&k, &v)| (k, v)).collect();
        pa.sort_unstable();
        pb.sort_unstable();
        a.resources == b.resources && a.loads == b.loads && a.values == b.values && a.errors == b.errors && ra == rb && pa == pb && sorted(&a.inst_load) == sorted(&b.inst_load) && sorted(&a.inst_dyn) == sorted(&b.inst_dyn)
    }

    #[test]
    fn plans_round_trip() {
        let user_ptr = Ptr::User(2);
        let table = Ptr::Mem(Arc::new(user_ptr.clone()), 0x20);
        let pair = Ptr::Pair(Arc::new((Prov::Const(0x1000), Prov::User(5))));
        let mut plan = Plan::default();
        plan.resources.push(Resource {
            kind: ResKind::Image,
            dwords: (0..8).map(|k| Prov::Mem(table.clone(), 4 * k)).collect(),
            written: false,
            read: true,
            formatted: true,
        });
        plan.resources.push(Resource {
            kind: ResKind::Buffer,
            dwords: vec![
                Prov::Op(SOp::Add, Arc::new((Prov::PtrLo(pair.clone(), 0), Prov::Const(16)))),
                Prov::DynHi(Arc::new((Prov::PtrHi(pair, 0), Prov::Unknown))),
                Prov::DynLo(Arc::new(Prov::User(7))),
                Prov::Op(SOp::Borrow, Arc::new((Prov::Unknown, Prov::Const(u32::MAX)))),
            ],
            written: true,
            read: false,
            formatted: false,
        });
        plan.inst_res.insert(0x40, (0, None));
        plan.inst_res.insert(0x88, (1, Some(0)));
        plan.loads.push(ScalarLoad { ptr: table, offset: 0x10, dwords: 4 });
        plan.loads.push(ScalarLoad { ptr: Ptr::Abs(0x12_3456_7890), offset: 0, dwords: 1 });
        plan.inst_load.insert(0x10, 0);
        plan.inst_load.insert(0x14, 1);
        plan.values.push(Prov::Op(SOp::BfeU, Arc::new((Prov::User(3), Prov::Const(0x0005_0004)))));
        plan.inst_dyn.insert(0x30, 0);
        plan.errors.push("unsupported thing at 0x44".into());
        assert!(keepable(&plan));
        let mut bytes = Vec::new();
        encode(&plan, &mut bytes);
        let back = decode(&mut Reader(&bytes)).unwrap();
        assert!(same(&plan, &back));
        // (The same plan, the same bytes; anything cut short is refused.)
        let mut again = Vec::new();
        encode(&back, &mut again);
        assert_eq!(bytes, again);
        for n in [0, 1, bytes.len() / 2, bytes.len() - 1] {
            assert!(decode(&mut Reader(&bytes[..n])).is_none(), "cut at {n}");
        }
        plan.inst_pc.insert(0x50, (0, 0));
        assert!(!keepable(&plan));
    }
}
