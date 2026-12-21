//! Small host-side compute kernels (hand-built SPIR-V) used by the renderer.

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Decoration, ExecutionMode, ExecutionModel, StorageClass};

/// Marks a tiled element with no linear counterpart (surface padding).
pub const NO_ELEMENT: u32 = 0xFFFF_FFFF;

/// `sotc --lds-oob-test`: 64 invocations with 1,024 dwords of workgroup memory:
/// each fills its own slot, then reads (`write`: stores) the slot at its own
/// index plus push constant 0, unchecked, and stores what it got in the
/// buffer at binding 0. What the device does with an index past the array.
pub fn lds_oob_cs(write: bool) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let u32t = b.type_int(32, 0);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_sb_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let out = global(&mut b, p_st, StorageClass::StorageBuffer);
    b.decorate(out, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    b.decorate(out, Decoration::Binding, [Operand::LiteralBit32(0)]);
    let pcs = b.type_struct([u32t]);
    b.decorate(pcs, Decoration::Block, []);
    b.member_decorate(pcs, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pcs, StorageClass::PushConstant);
    let p_in_u = b.type_pointer(None, StorageClass::Input, u32t);
    let lidx = global(&mut b, p_in_u, StorageClass::Input);
    b.decorate(lidx, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationIndex)]);
    let n = b.constant_bit32(u32t, 1024);
    let arr = b.type_array(u32t, n);
    let p_arr = b.type_pointer(None, StorageClass::Workgroup, arr);
    let p_wg_u = b.type_pointer(None, StorageClass::Workgroup, u32t);
    let lds = global(&mut b, p_arr, StorageClass::Workgroup);
    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let c0 = b.constant_bit32(u32t, 0);
    let wg = b.constant_bit32(u32t, spirv::Scope::Workgroup as u32);
    let sem = b.constant_bit32(u32t, (spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
    let i = b.load(u32t, None, lidx, None, []).unwrap();
    let ppc = b.access_chain(p_pc_u, None, pc, [c0]).unwrap();
    let idx = b.load(u32t, None, ppc, None, []).unwrap();
    let own = b.access_chain(p_wg_u, None, lds, [i]).unwrap();
    b.store(own, i, None, []).unwrap();
    b.control_barrier(wg, wg, sem).unwrap();
    let at = b.i_add(u32t, None, idx, i).unwrap();
    let p = b.access_chain(p_wg_u, None, lds, [at]).unwrap();
    let v = if write {
        b.store(p, i, None, []).unwrap();
        i
    } else {
        b.load(u32t, None, p, None, []).unwrap()
    };
    let po = b.access_chain(p_sb_u, None, out, [c0, i]).unwrap();
    b.store(po, v, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", [lidx]);
    b.execution_mode(func, ExecutionMode::LocalSize, [64, 1, 1]);
    b.module().assemble()
}

/// Element copy between a tiled surface (in guest memory, accessed in its
/// own memory order so host-memory traffic stays contiguous) and a linear
/// element array (device memory), for (de)tiling on the GPU.
///
/// Bindings (set 0): 0 = tiled surface dwords, 1 = map (linear element index
/// of each tiled element, or NO_ELEMENT), 2 = linear dwords. Push constants
/// (4 x u32): tiled element count, dwords per element (1, 2 or 4), tiled and
/// linear base (dwords). One invocation per tiled element, 64 per workgroup.
/// `tile == false` (detile): `lin[map[t]*k + j] = tiled[t*k + j]`;
/// `tile == true`: `tiled[t*k + j] = lin[map[t]*k + j]`.
pub fn remap_cs(tile: bool) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let v3u = b.type_vector(u32t, 3);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_sb_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let bufs: Vec<u32> = (0..3)
        .map(|i| {
            let v = global(&mut b, p_st, StorageClass::StorageBuffer);
            b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(i)]);
            v
        })
        .collect();
    let (tiled, map, lin) = (bufs[0], bufs[1], bufs[2]);
    let pcs = b.type_struct([u32t, u32t, u32t, u32t]);
    b.decorate(pcs, Decoration::Block, []);
    for m in 0..4 {
        b.member_decorate(pcs, m, Decoration::Offset, [Operand::LiteralBit32(m * 4)]);
    }
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pcs, StorageClass::PushConstant);
    let p_in_v3 = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in_v3, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);

    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let c0 = b.constant_bit32(u32t, 0);
    let c1 = b.constant_bit32(u32t, 1);
    let c2 = b.constant_bit32(u32t, 2);
    let c3 = b.constant_bit32(u32t, 3);
    let none = b.constant_bit32(u32t, NO_ELEMENT);
    let pc_field = |b: &mut Builder, m: u32| {
        let idx = b.constant_bit32(u32t, m);
        let p = b.access_chain(p_pc_u, None, pc, [idx]).unwrap();
        b.load(u32t, None, p, None, []).unwrap()
    };
    let n = pc_field(&mut b, 0);
    let kk = pc_field(&mut b, 1);
    let tiled_base = pc_field(&mut b, 2);
    let lin_base = pc_field(&mut b, 3);
    let g = b.load(v3u, None, gid, None, []).unwrap();
    let t = b.composite_extract(u32t, None, g, [0]).unwrap();
    let in_range = b.u_less_than(boolt, None, t, n).unwrap();
    let body = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(in_range, body, merge, []).unwrap();
    b.begin_block(Some(body)).unwrap();
    let pm = b.access_chain(p_sb_u, None, map, [c0, t]).unwrap();
    let e = b.load(u32t, None, pm, None, []).unwrap();
    let real = b.i_not_equal(boolt, None, e, none).unwrap();
    let elem_body = b.id();
    let elem_merge = b.id();
    b.selection_merge(elem_merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(real, elem_body, elem_merge, []).unwrap();
    b.begin_block(Some(elem_body)).unwrap();
    let tt = b.i_mul(u32t, None, t, kk).unwrap();
    let tt = b.i_add(u32t, None, tt, tiled_base).unwrap();
    let ll = b.i_mul(u32t, None, e, kk).unwrap();
    let ll = b.i_add(u32t, None, ll, lin_base).unwrap();
    let (src, s0, dst, d0) = if tile { (lin, ll, tiled, tt) } else { (tiled, tt, lin, ll) };
    let copy = |b: &mut Builder, j: u32| {
        let s = b.i_add(u32t, None, s0, j).unwrap();
        let d = b.i_add(u32t, None, d0, j).unwrap();
        let ps = b.access_chain(p_sb_u, None, src, [c0, s]).unwrap();
        let v = b.load(u32t, None, ps, None, []).unwrap();
        let pd = b.access_chain(p_sb_u, None, dst, [c0, d]).unwrap();
        b.store(pd, v, None, []).unwrap();
    };
    copy(&mut b, c0);
    // Further dwords of 64/128-bit elements.
    for (j, need) in [(c1, c1), (c2, c2), (c3, c2)] {
        let more = b.u_greater_than(boolt, None, kk, need).unwrap();
        let yes = b.id();
        let done = b.id();
        b.selection_merge(done, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(more, yes, done, []).unwrap();
        b.begin_block(Some(yes)).unwrap();
        copy(&mut b, j);
        b.branch(done).unwrap();
        b.begin_block(Some(done)).unwrap();
    }
    b.branch(elem_merge).unwrap();
    b.begin_block(Some(elem_merge)).unwrap();
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", [gid]);
    b.execution_mode(func, ExecutionMode::LocalSize, [64, 1, 1]);
    b.module().assemble()
}

/// Detiling of 8-bit surfaces, a linear dword (four horizontally adjacent
/// elements) per invocation: its elements lie in the tiled surface at byte
/// offset m + {0, 1, step, step + 1} (m even; `step` 2: contiguous, as in
/// linear and display-micro surfaces; 4: thin and depth micro tiles), so the
/// dword is the 16-bit half at m and the one at m + step. Without 8-bit
/// storage access a byte-granular copy would need atomics; this reads
/// dwords and writes one dword per invocation.
///
/// Bindings (set 0): 0 = tiled surface dwords, 1 = map (m of each linear
/// dword), 2 = linear dwords. Push constants (4 x u32): linear dword count,
/// step, linear base (dwords), unused. 64 invocations per workgroup.
pub fn gather8_cs() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let v3u = b.type_vector(u32t, 3);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_sb_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let bufs: Vec<u32> = (0..3)
        .map(|i| {
            let v = global(&mut b, p_st, StorageClass::StorageBuffer);
            b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(i)]);
            v
        })
        .collect();
    let (tiled, map, lin) = (bufs[0], bufs[1], bufs[2]);
    let pcs = b.type_struct([u32t, u32t, u32t, u32t]);
    b.decorate(pcs, Decoration::Block, []);
    for m in 0..4 {
        b.member_decorate(pcs, m, Decoration::Offset, [Operand::LiteralBit32(m * 4)]);
    }
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pcs, StorageClass::PushConstant);
    let p_in_v3 = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in_v3, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);

    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let c0 = b.constant_bit32(u32t, 0);
    let c2 = b.constant_bit32(u32t, 2);
    let c3 = b.constant_bit32(u32t, 3);
    let c16 = b.constant_bit32(u32t, 16);
    let lo16 = b.constant_bit32(u32t, 0xFFFF);
    let pc_field = |b: &mut Builder, m: u32| {
        let idx = b.constant_bit32(u32t, m);
        let p = b.access_chain(p_pc_u, None, pc, [idx]).unwrap();
        b.load(u32t, None, p, None, []).unwrap()
    };
    let n = pc_field(&mut b, 0);
    let step = pc_field(&mut b, 1);
    let lin_base = pc_field(&mut b, 2);
    let g = b.load(v3u, None, gid, None, []).unwrap();
    let i = b.composite_extract(u32t, None, g, [0]).unwrap();
    let in_range = b.u_less_than(boolt, None, i, n).unwrap();
    let body = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(in_range, body, merge, []).unwrap();
    b.begin_block(Some(body)).unwrap();
    let pm = b.access_chain(p_sb_u, None, map, [c0, i]).unwrap();
    let m = b.load(u32t, None, pm, None, []).unwrap();
    // The 16-bit half of the tiled surface at even byte offset `o`.
    let half = |b: &mut Builder, o: u32| {
        let w = b.shift_right_logical(u32t, None, o, c2).unwrap();
        let pw = b.access_chain(p_sb_u, None, tiled, [c0, w]).unwrap();
        let v = b.load(u32t, None, pw, None, []).unwrap();
        // ((o & 2) * 8): 0 or 16.
        let sel = b.bitwise_and(u32t, None, o, c2).unwrap();
        let sh = b.shift_left_logical(u32t, None, sel, c3).unwrap();
        let v = b.shift_right_logical(u32t, None, v, sh).unwrap();
        b.bitwise_and(u32t, None, v, lo16).unwrap()
    };
    let a = half(&mut b, m);
    let m2 = b.i_add(u32t, None, m, step).unwrap();
    let hi = half(&mut b, m2);
    let hi = b.shift_left_logical(u32t, None, hi, c16).unwrap();
    let v = b.bitwise_or(u32t, None, a, hi).unwrap();
    let li = b.i_add(u32t, None, i, lin_base).unwrap();
    let pl = b.access_chain(p_sb_u, None, lin, [c0, li]).unwrap();
    b.store(pl, v, None, []).unwrap();
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", [gid]);
    b.execution_mode(func, ExecutionMode::LocalSize, [64, 1, 1]);
    b.module().assemble()
}

/// Copies the pages of a written range whose bit is set in its page bitmap
/// (see `BindingKind::DirtyBits`) from the device to the host ring. With a
/// word map (`Spec::page_marks` 3: a word per page, nonzero = written): the
/// pages whose word is set, and their bits are set in the bitmap (zeroed
/// before) for the host's write-back.
///
/// Bindings (set 0): 0 = source dwords, 1 = destination dwords, 2 = bitmap
/// and word-map dwords (whole buffers). Push constants (10 x u32): page
/// count, byte offset of the range within its first page, range bytes,
/// source, destination, bitmap and word-map base (dwords; u32::MAX: no word
/// map), then (`tune wb_diff`) the base of the range's snapshot taken before
/// the batch wrote it (binding 2's dwords; u32::MAX: none), of the
/// changed-dword masks (binding 1's dwords: 32 per page, bit k of word w for
/// the page's dword 32w+k -- set where the range differs from its snapshot)
/// and of the snapshot's values of the changed dwords (binding 1's dwords, at
/// the range's offsets; the others not written).
/// One workgroup of 64 per page; the range's bytes [p*4096 - head,
/// (p+1)*4096 - head) ∩ [0, bytes) of page p.
pub fn dirty_copy_cs() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let v3u = b.type_vector(u32t, 3);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_sb_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let bufs: Vec<u32> = (0..3)
        .map(|i| {
            let v = global(&mut b, p_st, StorageClass::StorageBuffer);
            b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(i)]);
            v
        })
        .collect();
    let (src, dst, bits) = (bufs[0], bufs[1], bufs[2]);
    let pcs = b.type_struct([u32t, u32t, u32t, u32t, u32t, u32t, u32t, u32t, u32t, u32t]);
    b.decorate(pcs, Decoration::Block, []);
    for m in 0..10 {
        b.member_decorate(pcs, m, Decoration::Offset, [Operand::LiteralBit32(m * 4)]);
    }
    // (The page's changed-dword mask, built in workgroup memory.)
    let c32n = b.constant_bit32(u32t, 32);
    let marr = b.type_array(u32t, c32n);
    let p_marr = b.type_pointer(None, StorageClass::Workgroup, marr);
    let p_wg_u = b.type_pointer(None, StorageClass::Workgroup, u32t);
    let masks = global(&mut b, p_marr, StorageClass::Workgroup);
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pcs, StorageClass::PushConstant);
    let p_in_v3 = b.type_pointer(None, StorageClass::Input, v3u);
    let wg = global(&mut b, p_in_v3, StorageClass::Input);
    b.decorate(wg, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::WorkgroupId)]);
    let lid = global(&mut b, p_in_v3, StorageClass::Input);
    b.decorate(lid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationId)]);

    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let c0 = b.constant_bit32(u32t, 0);
    let c1 = b.constant_bit32(u32t, 1);
    let c2 = b.constant_bit32(u32t, 2);
    let c5 = b.constant_bit32(u32t, 5);
    let c12 = b.constant_bit32(u32t, 12);
    let c31 = b.constant_bit32(u32t, 31);
    let c4096 = b.constant_bit32(u32t, 4096);
    let pc_field = |b: &mut Builder, m: u32| {
        let idx = b.constant_bit32(u32t, m);
        let p = b.access_chain(p_pc_u, None, pc, [idx]).unwrap();
        b.load(u32t, None, p, None, []).unwrap()
    };
    let (npages, head, bytes) = (pc_field(&mut b, 0), pc_field(&mut b, 1), pc_field(&mut b, 2));
    let (src_dw, dst_dw, bits_dw) = (pc_field(&mut b, 3), pc_field(&mut b, 4), pc_field(&mut b, 5));
    let map_dw = pc_field(&mut b, 6);
    let (snap_dw, mask_dw, before_dw) = (pc_field(&mut b, 7), pc_field(&mut b, 8), pc_field(&mut b, 9));
    let g = b.load(v3u, None, wg, None, []).unwrap();
    let page = b.composite_extract(u32t, None, g, [0]).unwrap();
    let l = b.load(v3u, None, lid, None, []).unwrap();
    let lane = b.composite_extract(u32t, None, l, [0]).unwrap();
    // Dirty page in range?
    let wi = b.shift_right_logical(u32t, None, page, c5).unwrap();
    let wi = b.i_add(u32t, None, wi, bits_dw).unwrap();
    let pw = b.access_chain(p_sb_u, None, bits, [c0, wi]).unwrap();
    let w = b.load(u32t, None, pw, None, []).unwrap();
    let bi = b.bitwise_and(u32t, None, page, c31).unwrap();
    let bit = b.shift_right_logical(u32t, None, w, bi).unwrap();
    let bit = b.bitwise_and(u32t, None, bit, c1).unwrap();
    let bit_set = b.i_not_equal(boolt, None, bit, c0).unwrap();
    // (With a word map: the page's word; without, the bitmap's first word
    // is read in its place and not used.)
    let cmax = b.constant_bit32(u32t, u32::MAX);
    let has_map = b.i_not_equal(boolt, None, map_dw, cmax).unwrap();
    let mi = b.i_add(u32t, None, page, map_dw).unwrap();
    let mi = b.select(u32t, None, has_map, mi, bits_dw).unwrap();
    let pm = b.access_chain(p_sb_u, None, bits, [c0, mi]).unwrap();
    let mw = b.load(u32t, None, pm, None, []).unwrap();
    let map_set = b.i_not_equal(boolt, None, mw, c0).unwrap();
    let set = b.select(boolt, None, has_map, map_set, bit_set).unwrap();
    let in_range = b.u_less_than(boolt, None, page, npages).unwrap();
    let go = b.logical_and(boolt, None, set, in_range).unwrap();
    let body = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(go, body, merge, []).unwrap();
    b.begin_block(Some(body)).unwrap();
    // A word-mapped page's bit for the host (one lane).
    let lane0 = b.i_equal(boolt, None, lane, c0).unwrap();
    let set_bit = b.logical_and(boolt, None, has_map, lane0).unwrap();
    let sb = b.id();
    let sm = b.id();
    b.selection_merge(sm, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(set_bit, sb, sm, []).unwrap();
    b.begin_block(Some(sb)).unwrap();
    let one_bit = b.shift_left_logical(u32t, None, c1, bi).unwrap();
    let dev = b.constant_bit32(u32t, spirv::Scope::Device as u32);
    b.atomic_or(u32t, None, pw, dev, c0, one_bit).unwrap();
    b.branch(sm).unwrap();
    b.begin_block(Some(sm)).unwrap();
    let has_snap = b.i_not_equal(boolt, None, snap_dw, cmax).unwrap();
    let wscope = b.constant_bit32(u32t, spirv::Scope::Workgroup as u32);
    let wsem = b.constant_bit32(u32t, (spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
    let low32 = b.u_less_than(boolt, None, lane, c32n).unwrap();
    // (Only with a snapshot -- a push constant, the same for the whole
    // workgroup, so its barriers stay in uniform control flow.)
    {
        let hb = b.id();
        let hm = b.id();
        b.selection_merge(hm, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(has_snap, hb, hm, []).unwrap();
        b.begin_block(Some(hb)).unwrap();
        let zb = b.id();
        let zm = b.id();
        b.selection_merge(zm, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(low32, zb, zm, []).unwrap();
        b.begin_block(Some(zb)).unwrap();
        let pm0 = b.access_chain(p_wg_u, None, masks, [lane]).unwrap();
        b.store(pm0, c0, None, []).unwrap();
        b.branch(zm).unwrap();
        b.begin_block(Some(zm)).unwrap();
        b.control_barrier(wscope, wscope, wsem).unwrap();
        b.branch(hm).unwrap();
        b.begin_block(Some(hm)).unwrap();
    }
    // [start, end) in range bytes.
    let pstart = b.shift_left_logical(u32t, None, page, c12).unwrap();
    let past = b.u_greater_than(boolt, None, pstart, head).unwrap();
    let s0 = b.i_sub(u32t, None, pstart, head).unwrap();
    let start = b.select(u32t, None, past, s0, c0).unwrap();
    let e0 = b.i_add(u32t, None, pstart, c4096).unwrap();
    let e0 = b.i_sub(u32t, None, e0, head).unwrap();
    let short = b.u_less_than(boolt, None, e0, bytes).unwrap();
    let end = b.select(u32t, None, short, e0, bytes).unwrap();
    let d0 = b.shift_right_logical(u32t, None, start, c2).unwrap();
    let dend = b.shift_right_logical(u32t, None, end, c2).unwrap();
    let d0 = b.i_add(u32t, None, d0, lane).unwrap();
    for j in 0..16u32 {
        let off = b.constant_bit32(u32t, j * 64);
        let d = b.i_add(u32t, None, d0, off).unwrap();
        let ok = b.u_less_than(boolt, None, d, dend).unwrap();
        let yes = b.id();
        let done = b.id();
        b.selection_merge(done, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(ok, yes, done, []).unwrap();
        b.begin_block(Some(yes)).unwrap();
        let s = b.i_add(u32t, None, d, src_dw).unwrap();
        let ps = b.access_chain(p_sb_u, None, src, [c0, s]).unwrap();
        let v = b.load(u32t, None, ps, None, []).unwrap();
        let t = b.i_add(u32t, None, d, dst_dw).unwrap();
        let pd = b.access_chain(p_sb_u, None, dst, [c0, t]).unwrap();
        b.store(pd, v, None, []).unwrap();
        // (`tune wb_diff`: against the snapshot; a changed dword's bit.)
        {
            let sb2 = b.id();
            let sm2 = b.id();
            b.selection_merge(sm2, spirv::SelectionControl::NONE).unwrap();
            b.branch_conditional(has_snap, sb2, sm2, []).unwrap();
            b.begin_block(Some(sb2)).unwrap();
            let si = b.i_add(u32t, None, d, snap_dw).unwrap();
            let pse = b.access_chain(p_sb_u, None, bits, [c0, si]).unwrap();
            let before = b.load(u32t, None, pse, None, []).unwrap();
            let differs = b.i_not_equal(boolt, None, v, before).unwrap();
            let db = b.id();
            let dm = b.id();
            b.selection_merge(dm, spirv::SelectionControl::NONE).unwrap();
            b.branch_conditional(differs, db, dm, []).unwrap();
            b.begin_block(Some(db)).unwrap();
            // (Its value before, for the host's merge.)
            let bi2 = b.i_add(u32t, None, d, before_dw).unwrap();
            let pbo = b.access_chain(p_sb_u, None, dst, [c0, bi2]).unwrap();
            b.store(pbo, before, None, []).unwrap();
            // (The dword's slot in its page: (d*4 + head) mod 4096, / 4.)
            let byte = b.shift_left_logical(u32t, None, d, c2).unwrap();
            let byte = b.i_add(u32t, None, byte, head).unwrap();
            let c4095 = b.constant_bit32(u32t, 4095);
            let byte = b.bitwise_and(u32t, None, byte, c4095).unwrap();
            let slot = b.shift_right_logical(u32t, None, byte, c2).unwrap();
            let word = b.shift_right_logical(u32t, None, slot, c5).unwrap();
            let bitn = b.bitwise_and(u32t, None, slot, c31).unwrap();
            let one = b.shift_left_logical(u32t, None, c1, bitn).unwrap();
            let pmw = b.access_chain(p_wg_u, None, masks, [word]).unwrap();
            b.atomic_or(u32t, None, pmw, wscope, c0, one).unwrap();
            b.branch(dm).unwrap();
            b.begin_block(Some(dm)).unwrap();
            b.branch(sm2).unwrap();
            b.begin_block(Some(sm2)).unwrap();
        }
        b.branch(done).unwrap();
        b.begin_block(Some(done)).unwrap();
    }
    // The page's mask to the destination (`tune wb_diff`).
    {
        let hb = b.id();
        let hm = b.id();
        b.selection_merge(hm, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(has_snap, hb, hm, []).unwrap();
        b.begin_block(Some(hb)).unwrap();
        b.control_barrier(wscope, wscope, wsem).unwrap();
        b.branch(hm).unwrap();
        b.begin_block(Some(hm)).unwrap();
    }
    {
        let ob = b.id();
        let om = b.id();
        let o = b.logical_and(boolt, None, has_snap, low32).unwrap();
        b.selection_merge(om, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(o, ob, om, []).unwrap();
        b.begin_block(Some(ob)).unwrap();
        let pm1 = b.access_chain(p_wg_u, None, masks, [lane]).unwrap();
        let mv = b.load(u32t, None, pm1, None, []).unwrap();
        let pw32 = b.i_mul(u32t, None, page, c32n).unwrap();
        let mi2 = b.i_add(u32t, None, pw32, mask_dw).unwrap();
        let mi2 = b.i_add(u32t, None, mi2, lane).unwrap();
        let pmo = b.access_chain(p_sb_u, None, dst, [c0, mi2]).unwrap();
        b.store(pmo, mv, None, []).unwrap();
        b.branch(om).unwrap();
        b.begin_block(Some(om)).unwrap();
    }
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", [wg, lid]);
    b.execution_mode(func, ExecutionMode::LocalSize, [64, 1, 1]);
    b.module().assemble()
}

/// Validates the arguments of an indirect dispatch (three dwords in guest
/// memory, written by earlier GPU work) into a device buffer the dispatch
/// reads (vkCmdDispatchIndirect). Counts over the device's per-dimension
/// limits or more than `max_groups` workgroups in total become 0 x 0 x 0 (an
/// implausible count could keep the GPU busy for seconds; the CP rejected
/// such arguments the same way when it read them itself), and each rejection
/// is counted with its values for the log.
///
/// Bindings (set 0): 0 = source dwords, 1 = destination (x, y, z, 0),
/// 2 = diagnostics (rejections, last rejected x, y, z). Push constants
/// (5 x u32): source dword index, maximum x, y, z, maximum total groups.
/// One invocation.
pub fn indirect_args_cs() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_sb_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let bufs: Vec<u32> = (0..3)
        .map(|i| {
            let v = global(&mut b, p_st, StorageClass::StorageBuffer);
            b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(i)]);
            v
        })
        .collect();
    let (src, dst, diag) = (bufs[0], bufs[1], bufs[2]);
    let pcs = b.type_struct([u32t, u32t, u32t, u32t, u32t]);
    b.decorate(pcs, Decoration::Block, []);
    for m in 0..5 {
        b.member_decorate(pcs, m, Decoration::Offset, [Operand::LiteralBit32(m * 4)]);
    }
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pcs, StorageClass::PushConstant);

    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let c0 = b.constant_bit32(u32t, 0);
    let c1 = b.constant_bit32(u32t, 1);
    let c2 = b.constant_bit32(u32t, 2);
    let c3 = b.constant_bit32(u32t, 3);
    // (Scope Device, relaxed semantics.)
    let scope = b.constant_bit32(u32t, 1);
    let relaxed = b.constant_bit32(u32t, 0);
    let pc_field = |b: &mut Builder, m: u32| {
        let idx = b.constant_bit32(u32t, m);
        let p = b.access_chain(p_pc_u, None, pc, [idx]).unwrap();
        b.load(u32t, None, p, None, []).unwrap()
    };
    let at = pc_field(&mut b, 0);
    let (mx, my, mz, mg) = (pc_field(&mut b, 1), pc_field(&mut b, 2), pc_field(&mut b, 3), pc_field(&mut b, 4));
    let load = |b: &mut Builder, k: u32| {
        let i = b.i_add(u32t, None, at, k).unwrap();
        let p = b.access_chain(p_sb_u, None, src, [c0, i]).unwrap();
        b.load(u32t, None, p, None, []).unwrap()
    };
    let (x, y, z) = (load(&mut b, c0), load(&mut b, c1), load(&mut b, c2));
    let okx = b.u_less_than_equal(boolt, None, x, mx).unwrap();
    let oky = b.u_less_than_equal(boolt, None, y, my).unwrap();
    let okz = b.u_less_than_equal(boolt, None, z, mz).unwrap();
    // x * y * z <= max_groups without overflow: y <= max / x, z <= max / xy.
    let total_ok = |b: &mut Builder, f: u32, g: u32| {
        let f0 = b.i_equal(boolt, None, f, c0).unwrap();
        let d = b.select(u32t, None, f0, c1, f).unwrap();
        let q = b.u_div(u32t, None, mg, d).unwrap();
        let le = b.u_less_than_equal(boolt, None, g, q).unwrap();
        b.logical_or(boolt, None, f0, le).unwrap()
    };
    let ok_xy = total_ok(&mut b, x, y);
    let xy = b.i_mul(u32t, None, x, y).unwrap();
    let ok_z = total_ok(&mut b, xy, z);
    let mut ok = b.logical_and(boolt, None, okx, oky).unwrap();
    for t in [okz, ok_xy, ok_z] {
        ok = b.logical_and(boolt, None, ok, t).unwrap();
    }
    for (k, v) in [(c0, x), (c1, y), (c2, z)] {
        let s = b.select(u32t, None, ok, v, c0).unwrap();
        let p = b.access_chain(p_sb_u, None, dst, [c0, k]).unwrap();
        b.store(p, s, None, []).unwrap();
    }
    let p = b.access_chain(p_sb_u, None, dst, [c0, c3]).unwrap();
    b.store(p, c0, None, []).unwrap();
    let rejected = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(ok, merge, rejected, []).unwrap();
    b.begin_block(Some(rejected)).unwrap();
    let p = b.access_chain(p_sb_u, None, diag, [c0, c0]).unwrap();
    b.atomic_i_add(u32t, None, p, scope, relaxed, c1).unwrap();
    for (k, v) in [(c1, x), (c2, y), (c3, z)] {
        let p = b.access_chain(p_sb_u, None, diag, [c0, k]).unwrap();
        b.store(p, v, None, []).unwrap();
    }
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", []);
    b.execution_mode(func, ExecutionMode::LocalSize, [1, 1, 1]);
    b.module().assemble()
}

/// Prepares an indirect draw whose arguments earlier GPU work wrote (their
/// device copy) for vkCmdDraw(Indexed)Indirect without the CP reading them:
/// the title's {count, instances, start, [base vertex,] start instance}
/// become the Vulkan command {count, instances, first index (indexed; first
/// vertex 0 otherwise), vertex offset (VGT_INDX_OFFSET, indexed), first
/// instance 0}, and the base vertex / start instance go to the vertex stage's user-data dwords the CP
/// passes them in (what the CP does when it reads the arguments itself).
/// Implausible counts (more than the maximum instances, or count x instances
/// over the maximum work) and indexed draws past the index buffer draw
/// nothing (instance count 0) and are counted for the log.
///
/// Bindings (set 0): 0 = source dwords, 1 = destination command (5 dwords),
/// 2 = the vertex stage's SGPR data, 3 = diagnostics (rejections, last
/// rejected count, instances, start). Push constants (8 x u32): source dword
/// index, indexed (0/1), SGPR data dword of the base vertex and of the start
/// instance (u32::MAX: none), index buffer size in indices, maximum count x
/// instances, maximum instances, vertex offset of indexed draws. One
/// invocation.
pub fn indirect_draw_cs() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_sb_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let bufs: Vec<u32> = (0..4)
        .map(|i| {
            let v = global(&mut b, p_st, StorageClass::StorageBuffer);
            b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(i)]);
            v
        })
        .collect();
    let (src, dst, sgpr, diag) = (bufs[0], bufs[1], bufs[2], bufs[3]);
    let pcs = b.type_struct([u32t; 8]);
    b.decorate(pcs, Decoration::Block, []);
    for m in 0..8 {
        b.member_decorate(pcs, m, Decoration::Offset, [Operand::LiteralBit32(m * 4)]);
    }
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pcs, StorageClass::PushConstant);

    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let c: Vec<u32> = (0..5).map(|k| b.constant_bit32(u32t, k)).collect();
    let none = b.constant_bit32(u32t, u32::MAX);
    // (Scope Device, relaxed semantics.)
    let scope = b.constant_bit32(u32t, 1);
    let relaxed = b.constant_bit32(u32t, 0);
    let pc_field = |b: &mut Builder, m: u32| {
        let idx = b.constant_bit32(u32t, m);
        let p = b.access_chain(p_pc_u, None, pc, [idx]).unwrap();
        b.load(u32t, None, p, None, []).unwrap()
    };
    let at = pc_field(&mut b, 0);
    let indexed_u = pc_field(&mut b, 1);
    let (vk, ik, nidx, maxw, maxi) = (pc_field(&mut b, 2), pc_field(&mut b, 3), pc_field(&mut b, 4), pc_field(&mut b, 5), pc_field(&mut b, 6));
    let vofs = pc_field(&mut b, 7);
    let indexed = b.i_not_equal(boolt, None, indexed_u, c[0]).unwrap();
    let load_at = |b: &mut Builder, k: u32| {
        let i = b.i_add(u32t, None, at, k).unwrap();
        let p = b.access_chain(p_sb_u, None, src, [c[0], i]).unwrap();
        b.load(u32t, None, p, None, []).unwrap()
    };
    let (count, inst, w2, w3) = (load_at(&mut b, c[0]), load_at(&mut b, c[1]), load_at(&mut b, c[2]), load_at(&mut b, c[3]));
    // (Non-indexed arguments are 4 dwords: their fifth is not read.)
    let k4 = b.select(u32t, None, indexed, c[4], c[3]).unwrap();
    let w4 = load_at(&mut b, k4);
    let base_vertex = b.select(u32t, None, indexed, w3, w2).unwrap();
    let start_inst = b.select(u32t, None, indexed, w4, w3).unwrap();
    // instances <= max, count x instances <= max work (without overflow).
    let ok_i = b.u_less_than_equal(boolt, None, inst, maxi).unwrap();
    let count0 = b.i_equal(boolt, None, count, c[0]).unwrap();
    let d = b.select(u32t, None, count0, c[1], count).unwrap();
    let q = b.u_div(u32t, None, maxw, d).unwrap();
    let le = b.u_less_than_equal(boolt, None, inst, q).unwrap();
    let ok_w = b.logical_or(boolt, None, count0, le).unwrap();
    // Indexed: start + count within the index buffer.
    let in1 = b.u_less_than_equal(boolt, None, w2, nidx).unwrap();
    let rem = b.i_sub(u32t, None, nidx, w2).unwrap();
    let in2 = b.u_less_than_equal(boolt, None, count, rem).unwrap();
    let in_ib = b.logical_and(boolt, None, in1, in2).unwrap();
    let not_indexed = b.logical_not(boolt, None, indexed).unwrap();
    let ok_ib = b.logical_or(boolt, None, not_indexed, in_ib).unwrap();
    let ok_iw = b.logical_and(boolt, None, ok_i, ok_w).unwrap();
    let ok = b.logical_and(boolt, None, ok_iw, ok_ib).unwrap();
    let out_inst = b.select(u32t, None, ok, inst, c[0]).unwrap();
    let first = b.select(u32t, None, indexed, w2, c[0]).unwrap();
    // (Non-indexed: dword 3 is the first instance.)
    let d3 = b.select(u32t, None, indexed, vofs, c[0]).unwrap();
    for (k, v) in [(c[0], count), (c[1], out_inst), (c[2], first), (c[3], d3), (c[4], c[0])] {
        let p = b.access_chain(p_sb_u, None, dst, [c[0], k]).unwrap();
        b.store(p, v, None, []).unwrap();
    }
    // The user-data dwords (when the draw passes them).
    for (k, v) in [(vk, base_vertex), (ik, start_inst)] {
        let has = b.i_not_equal(boolt, None, k, none).unwrap();
        let then = b.id();
        let merge = b.id();
        b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(has, then, merge, []).unwrap();
        b.begin_block(Some(then)).unwrap();
        let p = b.access_chain(p_sb_u, None, sgpr, [c[0], k]).unwrap();
        b.store(p, v, None, []).unwrap();
        b.branch(merge).unwrap();
        b.begin_block(Some(merge)).unwrap();
    }
    let rejected = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(ok, merge, rejected, []).unwrap();
    b.begin_block(Some(rejected)).unwrap();
    let p = b.access_chain(p_sb_u, None, diag, [c[0], c[0]]).unwrap();
    b.atomic_i_add(u32t, None, p, scope, relaxed, c[1]).unwrap();
    for (k, v) in [(c[1], count), (c[2], inst), (c[3], w2)] {
        let p = b.access_chain(p_sb_u, None, diag, [c[0], k]).unwrap();
        b.store(p, v, None, []).unwrap();
    }
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", []);
    b.execution_mode(func, ExecutionMode::LocalSize, [1, 1, 1]);
    b.module().assemble()
}

/// Common setup of the metadata kernels: two storage buffers (0 = metadata
/// dwords, 1 = predicates) and four u32 push constants, loaded at the start
/// of `main` (the builder is left in its first block).
struct MetaKernel {
    b: Builder,
    u32t: u32,
    boolt: u32,
    p_sb_u: u32,
    meta: u32,
    pred: u32,
    pc: [u32; 4],
    func: u32,
}

fn meta_kernel() -> MetaKernel {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_sb_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let bufs: Vec<u32> = (0..2)
        .map(|i| {
            let v = global(&mut b, p_st, StorageClass::StorageBuffer);
            b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(i)]);
            v
        })
        .collect();
    let pcs = b.type_struct([u32t, u32t, u32t, u32t]);
    b.decorate(pcs, Decoration::Block, []);
    for m in 0..4 {
        b.member_decorate(pcs, m, Decoration::Offset, [Operand::LiteralBit32(m * 4)]);
    }
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pcv = global(&mut b, p_pcs, StorageClass::PushConstant);
    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let mut pc = [0u32; 4];
    for (m, slot) in pc.iter_mut().enumerate() {
        let idx = b.constant_bit32(u32t, m as u32);
        let p = b.access_chain(p_pc_u, None, pcv, [idx]).unwrap();
        *slot = b.load(u32t, None, p, None, []).unwrap();
    }
    MetaKernel { b, u32t, boolt, p_sb_u, meta: bufs[0], pred: bufs[1], pc, func }
}

/// Samples a render target's compression metadata on the GPU -- the 48
/// dwords the renderer's CPU probe reads: the first, middle and last 16 --
/// into clear predicates for VK_EXT_conditional_rendering. HTILE (mode 0):
/// depth cleared when every sample's ZMask [3:0] is 0, stencil (with stencil
/// tiles) when every SMem [9:8] is 0; CMASK (mode 1): cleared when every
/// sample is 0. Bindings (set 0): 0 = metadata dwords, 1 = predicates
/// (depth, stencil, color, any; 1 or 0). Push constants (4 x u32): first
/// dword index, dword count (at least 32), mode, stencil tiles. One
/// invocation.
pub fn meta_probe_cs() -> Vec<u32> {
    let MetaKernel { mut b, u32t, boolt, p_sb_u, meta, pred, pc, func } = meta_kernel();
    let [at, n, mode, st] = pc;
    let c0 = b.constant_bit32(u32t, 0);
    let c1 = b.constant_bit32(u32t, 1);
    let c3 = b.constant_bit32(u32t, 3);
    let c8 = b.constant_bit32(u32t, 8);
    let c15 = b.constant_bit32(u32t, 15);
    let c16 = b.constant_bit32(u32t, 16);
    let half = b.shift_right_logical(u32t, None, n, c1).unwrap();
    let tail = b.i_sub(u32t, None, n, c16).unwrap();
    let (mut z, mut s, mut col) = (c0, c0, c0);
    for k in 0..48u32 {
        let (start, j) = match k / 16 {
            0 => (c0, k),
            1 => (half, k - 16),
            _ => (tail, k - 32),
        };
        let jc = b.constant_bit32(u32t, j);
        let idx = b.i_add(u32t, None, start, jc).unwrap();
        let i = b.i_add(u32t, None, at, idx).unwrap();
        let p = b.access_chain(p_sb_u, None, meta, [c0, i]).unwrap();
        let w = b.load(u32t, None, p, None, []).unwrap();
        let zm = b.bitwise_and(u32t, None, w, c15).unwrap();
        z = b.bitwise_or(u32t, None, z, zm).unwrap();
        let sh = b.shift_right_logical(u32t, None, w, c8).unwrap();
        let sm = b.bitwise_and(u32t, None, sh, c3).unwrap();
        s = b.bitwise_or(u32t, None, s, sm).unwrap();
        col = b.bitwise_or(u32t, None, col, w).unwrap();
    }
    let is_h = b.i_equal(boolt, None, mode, c0).unwrap();
    let is_c = b.i_equal(boolt, None, mode, c1).unwrap();
    let z0 = b.i_equal(boolt, None, z, c0).unwrap();
    let s0 = b.i_equal(boolt, None, s, c0).unwrap();
    let col0 = b.i_equal(boolt, None, col, c0).unwrap();
    let st_on = b.i_not_equal(boolt, None, st, c0).unwrap();
    let depth = b.logical_and(boolt, None, is_h, z0).unwrap();
    let stencil = b.logical_and(boolt, None, is_h, s0).unwrap();
    let stencil = b.logical_and(boolt, None, stencil, st_on).unwrap();
    let color = b.logical_and(boolt, None, is_c, col0).unwrap();
    let any = b.logical_or(boolt, None, depth, stencil).unwrap();
    let any = b.logical_or(boolt, None, any, color).unwrap();
    for (k, v) in [depth, stencil, color, any].into_iter().enumerate() {
        let kc = b.constant_bit32(u32t, k as u32);
        let x = b.select(u32t, None, v, c1, c0).unwrap();
        let p = b.access_chain(p_sb_u, None, pred, [c0, kc]).unwrap();
        b.store(p, x, None, []).unwrap();
    }
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", []);
    b.execution_mode(func, ExecutionMode::LocalSize, [1, 1, 1]);
    b.module().assemble()
}

/// After `meta_probe_cs`: when it found a clear (predicate `any`), writes the
/// expanded state (all bits set) over the whole metadata surface, as the
/// hardware leaves tiles once rendered (a later write near the metadata must
/// not make the old cleared state apply again). Bindings and push constants
/// as `meta_probe_cs` (first dword index, dword count). 64 invocations per
/// workgroup, one dword each.
pub fn meta_expand_cs() -> Vec<u32> {
    let MetaKernel { mut b, u32t, boolt, p_sb_u, meta, pred, pc, func } = meta_kernel();
    let [at, n, _, _] = pc;
    let v3u = b.type_vector(u32t, 3);
    let p_in_v3 = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in_v3, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let c0 = b.constant_bit32(u32t, 0);
    let c3 = b.constant_bit32(u32t, 3);
    let all = b.constant_bit32(u32t, 0xFFFF_FFFF);
    let g = b.load(v3u, None, gid, None, []).unwrap();
    let t = b.composite_extract(u32t, None, g, [0]).unwrap();
    let pa = b.access_chain(p_sb_u, None, pred, [c0, c3]).unwrap();
    let any = b.load(u32t, None, pa, None, []).unwrap();
    let in_range = b.u_less_than(boolt, None, t, n).unwrap();
    let applied = b.i_not_equal(boolt, None, any, c0).unwrap();
    let go = b.logical_and(boolt, None, in_range, applied).unwrap();
    let body = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(go, body, merge, []).unwrap();
    b.begin_block(Some(body)).unwrap();
    let i = b.i_add(u32t, None, at, t).unwrap();
    let p = b.access_chain(p_sb_u, None, meta, [c0, i]).unwrap();
    b.store(p, all, None, []).unwrap();
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", [gid]);
    b.execution_mode(func, ExecutionMode::LocalSize, [64, 1, 1]);
    b.module().assemble()
}

/// Copies the texels of a depth image (a depth view, fetched by integer
/// coordinates) into a color storage image (R32/R16, written without a
/// format) in one pass, for sampling through a smaller T# than the depth
/// target (instead of depth -> buffer -> color transfers). Bindings (set 0):
/// 0 = the depth view (sampled image), 1 = the color image (storage image).
/// Push constants (2 x u32): width, height. 8x8 invocations per workgroup.
pub fn depth_copy_cs() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let img_t = b.type_image(f32t, spirv::Dim::Dim2D, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
    let st_t = b.type_image(f32t, spirv::Dim::Dim2D, 0, 0, 0, 2, spirv::ImageFormat::Unknown, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img_t);
    let p_st = b.type_pointer(None, StorageClass::UniformConstant, st_t);
    let src = global(&mut b, p_img, StorageClass::UniformConstant);
    let dst = global(&mut b, p_st, StorageClass::UniformConstant);
    for (v, binding) in [(src, 0), (dst, 1)] {
        b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(binding)]);
    }
    b.decorate(dst, Decoration::NonReadable, []);
    let pcs = b.type_struct([u32t, u32t]);
    b.decorate(pcs, Decoration::Block, []);
    for m in 0..2 {
        b.member_decorate(pcs, m, Decoration::Offset, [Operand::LiteralBit32(m * 4)]);
    }
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pcs, StorageClass::PushConstant);
    let p_in_v3 = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in_v3, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);

    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let c0 = b.constant_bit32(u32t, 0);
    let c1 = b.constant_bit32(u32t, 1);
    let lod0 = b.constant_bit32(i32t, 0);
    let pw = b.access_chain(p_pc_u, None, pc, [c0]).unwrap();
    let w = b.load(u32t, None, pw, None, []).unwrap();
    let ph = b.access_chain(p_pc_u, None, pc, [c1]).unwrap();
    let h = b.load(u32t, None, ph, None, []).unwrap();
    let g = b.load(v3u, None, gid, None, []).unwrap();
    let x = b.composite_extract(u32t, None, g, [0]).unwrap();
    let y = b.composite_extract(u32t, None, g, [1]).unwrap();
    let in_x = b.u_less_than(boolt, None, x, w).unwrap();
    let in_y = b.u_less_than(boolt, None, y, h).unwrap();
    let inside = b.logical_and(boolt, None, in_x, in_y).unwrap();
    let body = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(inside, body, merge, []).unwrap();
    b.begin_block(Some(body)).unwrap();
    let xi = b.bitcast(i32t, None, x).unwrap();
    let yi = b.bitcast(i32t, None, y).unwrap();
    let at = b.composite_construct(v2i, None, [xi, yi]).unwrap();
    let si = b.load(img_t, None, src, None, []).unwrap();
    let v = b.image_fetch(v4f, None, si, at, Some(spirv::ImageOperands::LOD), [Operand::IdRef(lod0)]).unwrap();
    let di = b.load(st_t, None, dst, None, []).unwrap();
    b.image_write(di, at, v, None, []).unwrap();
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", [gid]);
    b.execution_mode(func, ExecutionMode::LocalSize, [8, 8, 1]);
    b.module().assemble()
}

/// The title's temporal AA output written from an upscaler's (`gpu::upscale`):
/// rgb times the frame's exposure (a float in a buffer the title's
/// ComputeExposure wrote), alpha the title's per-pixel flags -- bits 2-5 of
/// the stencil copy, OR'd with `alpha_hi` -- as its TAA leaves them. Set 0:
/// binding 0 the upscaler's output (sampled, fetched), 1 the stencil copy
/// (sampled, uint), 2 the exposure buffer (storage, dwords), 3 the title's
/// output (storage image, rgba16f). Push constants (u32): width, height, the
/// exposure's dword index in binding 2, flags (1: times the exposure, 2:
/// alpha from the stencil), alpha_hi. 8x8 invocations per workgroup.
pub fn upscale_fixup_cs() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v4u = b.type_vector(u32t, 4);
    let v4f = b.type_vector(f32t, 4);
    let img_t = b.type_image(f32t, spirv::Dim::Dim2D, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
    let uimg_t = b.type_image(u32t, spirv::Dim::Dim2D, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
    let st_t = b.type_image(f32t, spirv::Dim::Dim2D, 0, 0, 0, 2, spirv::ImageFormat::Rgba16f, None);
    let rt = b.type_runtime_array(u32t);
    b.decorate(rt, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let buf_t = b.type_struct([rt]);
    b.decorate(buf_t, Decoration::Block, []);
    b.member_decorate(buf_t, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img_t);
    let p_uimg = b.type_pointer(None, StorageClass::UniformConstant, uimg_t);
    let p_st = b.type_pointer(None, StorageClass::UniformConstant, st_t);
    let p_buf = b.type_pointer(None, StorageClass::StorageBuffer, buf_t);
    let p_buf_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let src = global(&mut b, p_img, StorageClass::UniformConstant);
    let stencil = global(&mut b, p_uimg, StorageClass::UniformConstant);
    let expo = global(&mut b, p_buf, StorageClass::StorageBuffer);
    let dst = global(&mut b, p_st, StorageClass::UniformConstant);
    for (v, binding) in [(src, 0), (stencil, 1), (expo, 2), (dst, 3)] {
        b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(binding)]);
    }
    b.decorate(expo, Decoration::NonWritable, []);
    b.decorate(dst, Decoration::NonReadable, []);
    let pcs = b.type_struct([u32t, u32t, u32t, u32t, u32t]);
    b.decorate(pcs, Decoration::Block, []);
    for m in 0..5 {
        b.member_decorate(pcs, m, Decoration::Offset, [Operand::LiteralBit32(m * 4)]);
    }
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pcs, StorageClass::PushConstant);
    let p_in_v3 = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in_v3, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);

    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let cu = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let lod0 = b.constant_bit32(i32t, 0);
    let member = |b: &mut Builder, m: u32| {
        let idx = b.constant_bit32(u32t, m);
        let p = b.access_chain(p_pc_u, None, pc, [idx]).unwrap();
        b.load(u32t, None, p, None, []).unwrap()
    };
    let w = member(&mut b, 0);
    let h = member(&mut b, 1);
    let ei = member(&mut b, 2);
    let flags = member(&mut b, 3);
    let alpha_hi = member(&mut b, 4);
    let g = b.load(v3u, None, gid, None, []).unwrap();
    let x = b.composite_extract(u32t, None, g, [0]).unwrap();
    let y = b.composite_extract(u32t, None, g, [1]).unwrap();
    let in_x = b.u_less_than(boolt, None, x, w).unwrap();
    let in_y = b.u_less_than(boolt, None, y, h).unwrap();
    let inside = b.logical_and(boolt, None, in_x, in_y).unwrap();
    let body = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(inside, body, merge, []).unwrap();
    b.begin_block(Some(body)).unwrap();
    let xi = b.bitcast(i32t, None, x).unwrap();
    let yi = b.bitcast(i32t, None, y).unwrap();
    let at = b.composite_construct(v2i, None, [xi, yi]).unwrap();
    let si = b.load(img_t, None, src, None, []).unwrap();
    let c = b.image_fetch(v4f, None, si, at, Some(spirv::ImageOperands::LOD), [Operand::IdRef(lod0)]).unwrap();
    // The exposure (flags & 1), else 1.
    let zero = cu(&mut b, 0);
    let one = cu(&mut b, 1);
    let two = cu(&mut b, 2);
    let pe = b.access_chain(p_buf_u, None, expo, [zero, ei]).unwrap();
    let eu = b.load(u32t, None, pe, None, []).unwrap();
    let ef = b.bitcast(f32t, None, eu).unwrap();
    let f1 = b.bitwise_and(u32t, None, flags, one).unwrap();
    let use_e = b.i_not_equal(boolt, None, f1, zero).unwrap();
    let onef = b.constant_bit32(f32t, 1f32.to_bits());
    let e = b.select(f32t, None, use_e, ef, onef).unwrap();
    let r = b.composite_extract(f32t, None, c, [0]).unwrap();
    let gg = b.composite_extract(f32t, None, c, [1]).unwrap();
    let bb = b.composite_extract(f32t, None, c, [2]).unwrap();
    let a = b.composite_extract(f32t, None, c, [3]).unwrap();
    let r = b.f_mul(f32t, None, r, e).unwrap();
    let gg = b.f_mul(f32t, None, gg, e).unwrap();
    let bb = b.f_mul(f32t, None, bb, e).unwrap();
    // The alpha (flags & 2): ((stencil >> 2) & 15) | alpha_hi, as a float.
    let sti = b.load(uimg_t, None, stencil, None, []).unwrap();
    let s = b.image_fetch(v4u, None, sti, at, Some(spirv::ImageOperands::LOD), [Operand::IdRef(lod0)]).unwrap();
    let s0 = b.composite_extract(u32t, None, s, [0]).unwrap();
    let s2 = b.shift_right_logical(u32t, None, s0, two).unwrap();
    let fifteen = cu(&mut b, 15);
    let bits = b.bitwise_and(u32t, None, s2, fifteen).unwrap();
    let bits = b.bitwise_or(u32t, None, bits, alpha_hi).unwrap();
    let af = b.convert_u_to_f(f32t, None, bits).unwrap();
    let f2 = b.bitwise_and(u32t, None, flags, two).unwrap();
    let use_s = b.i_not_equal(boolt, None, f2, zero).unwrap();
    let a = b.select(f32t, None, use_s, af, a).unwrap();
    let px = b.composite_construct(v4f, None, [r, gg, bb, a]).unwrap();
    let di = b.load(st_t, None, dst, None, []).unwrap();
    b.image_write(di, at, px, None, []).unwrap();
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", [gid]);
    b.execution_mode(func, ExecutionMode::LocalSize, [8, 8, 1]);
    b.module().assemble()
}

/// The presenter's pass over the finished frame (`gpu::vk::present`):
/// contrast-adaptive sharpening (AMD FidelityFX CAS's formula, MIT: from the
/// cross neighbourhood's minimum and maximum each channel's amplitude
/// sqrt(min(mn, 1 - mx) / mx), weighted by -1 / mix(8, 5, sharpness)), then
/// an overlay -- a pop-up drawn by the port -- blended at its rectangle.
/// Set 0: binding 0 the frame (sampled), 1 the output (storage, rgba8),
/// 2 the overlay (sampled). Push constants: width, height (u32), sharpness
/// (f32, 0 = off), overlay x, y (i32), width, height (u32), opacity (f32).
pub fn present_post_cs() -> Vec<u32> {
    present_post(false, false)
}

/// `present_post_cs` for the native renderer's table of images: its three images are entries of the arrays at binding 0 (read)
/// and 1 (written), at the indices in push constants 9, 10 and 11 (the picture, the result, the overlay).
pub fn present_post_table_cs() -> Vec<u32> {
    present_post(false, true)
}

/// `present_post_cs` for an HDR10 swapchain: the result (the game's
/// sRGB-encoded picture, sharpened, the pop-up over it) decoded to linear
/// BT.709, taken to BT.2020, scaled to the paper white (push constant 8,
/// nits) and PQ-encoded (SMPTE ST 2084) into an A2B10G10R10 image.
pub fn present_post_hdr_cs() -> Vec<u32> {
    present_post(true, false)
}

fn present_post(hdr: bool, table: bool) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    if table {
        b.capability(spirv::Capability::RuntimeDescriptorArray);
        b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
        b.extension("SPV_EXT_descriptor_indexing");
    }
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let glsl = b.ext_inst_import("GLSL.std.450");
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v3f = b.type_vector(f32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let img_t = b.type_image(f32t, spirv::Dim::Dim2D, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
    // (HDR: the A2B10G10R10 image written without a format in the shader --
    // shaderStorageImageWriteWithoutFormat, which the port requires.)
    if hdr {
        b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    }
    let st_t = b.type_image(f32t, spirv::Dim::Dim2D, 0, 0, 0, 2, if hdr || table { spirv::ImageFormat::Unknown } else { spirv::ImageFormat::Rgba8 }, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img_t);
    let p_st = b.type_pointer(None, StorageClass::UniformConstant, st_t);
    let (src, dst, ovl);
    if table {
        let a_img = b.type_runtime_array(img_t);
        let a_st = b.type_runtime_array(st_t);
        let pa_img = b.type_pointer(None, StorageClass::UniformConstant, a_img);
        let pa_st = b.type_pointer(None, StorageClass::UniformConstant, a_st);
        src = global(&mut b, pa_img, StorageClass::UniformConstant);
        dst = global(&mut b, pa_st, StorageClass::UniformConstant);
        ovl = src;
        for (v, binding) in [(src, 0), (dst, 1)] {
            b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(binding)]);
        }
    } else {
        src = global(&mut b, p_img, StorageClass::UniformConstant);
        dst = global(&mut b, p_st, StorageClass::UniformConstant);
        ovl = global(&mut b, p_img, StorageClass::UniformConstant);
        for (v, binding) in [(src, 0), (dst, 1), (ovl, 2)] {
            b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(binding)]);
        }
    }
    b.decorate(dst, Decoration::NonReadable, []);
    let pcs = b.type_struct([u32t, u32t, f32t, i32t, i32t, u32t, u32t, f32t, f32t, u32t, u32t, u32t]);
    b.decorate(pcs, Decoration::Block, []);
    for m in 0..12 {
        b.member_decorate(pcs, m, Decoration::Offset, [Operand::LiteralBit32(m * 4)]);
    }
    let p_pcs = b.type_pointer(None, StorageClass::PushConstant, pcs);
    let p_pc_u = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_pc_i = b.type_pointer(None, StorageClass::PushConstant, i32t);
    let p_pc_f = b.type_pointer(None, StorageClass::PushConstant, f32t);
    let pc = global(&mut b, p_pcs, StorageClass::PushConstant);
    let p_in_v3 = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in_v3, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);

    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let ci = |b: &mut Builder, v: i32| b.constant_bit32(i32t, v as u32);
    let cu = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let cf = |b: &mut Builder, v: f32| b.constant_bit32(f32t, v.to_bits());
    let lod0 = ci(&mut b, 0);
    let member = |b: &mut Builder, ty: u32, ptr_ty: u32, m: u32| {
        let idx = b.constant_bit32(u32t, m);
        let p = b.access_chain(ptr_ty, None, pc, [idx]).unwrap();
        b.load(ty, None, p, None, []).unwrap()
    };
    let w = member(&mut b, u32t, p_pc_u, 0);
    let h = member(&mut b, u32t, p_pc_u, 1);
    let sharp = member(&mut b, f32t, p_pc_f, 2);
    let ox = member(&mut b, i32t, p_pc_i, 3);
    let oy = member(&mut b, i32t, p_pc_i, 4);
    let ow = member(&mut b, u32t, p_pc_u, 5);
    let oh = member(&mut b, u32t, p_pc_u, 6);
    let opacity = member(&mut b, f32t, p_pc_f, 7);
    let white = member(&mut b, f32t, p_pc_f, 8);
    // (The table's entries, where the images come from it.)
    let entry: [u32; 3] = if table { [9, 10, 11].map(|m| member(&mut b, u32t, p_pc_u, m)) } else { [0; 3] };
    let g = b.load(v3u, None, gid, None, []).unwrap();
    let x = b.composite_extract(u32t, None, g, [0]).unwrap();
    let y = b.composite_extract(u32t, None, g, [1]).unwrap();
    let in_x = b.u_less_than(boolt, None, x, w).unwrap();
    let in_y = b.u_less_than(boolt, None, y, h).unwrap();
    let inside = b.logical_and(boolt, None, in_x, in_y).unwrap();
    let body = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(inside, body, merge, []).unwrap();
    b.begin_block(Some(body)).unwrap();
    let xi = b.bitcast(i32t, None, x).unwrap();
    let yi = b.bitcast(i32t, None, y).unwrap();
    let wi = b.bitcast(i32t, None, w).unwrap();
    let hi = b.bitcast(i32t, None, h).unwrap();
    let one_i = ci(&mut b, 1);
    let zero_i = ci(&mut b, 0);
    let wm1 = b.i_sub(i32t, None, wi, one_i).unwrap();
    let hm1 = b.i_sub(i32t, None, hi, one_i).unwrap();
    // The frame at (x + dx, y + dy), clamped to the image: its rgb.
    let fetch = |b: &mut Builder, img: u32, px: u32, py: u32| -> u32 {
        let at = b.composite_construct(v2i, None, [px, py]).unwrap();
        let img = if table { b.access_chain(p_img, None, img, [if img == ovl && img != src { entry[2] } else { entry[0] }]).unwrap() } else { img };
        let im = b.load(img_t, None, img, None, []).unwrap();
        b.image_fetch(v4f, None, im, at, Some(spirv::ImageOperands::LOD), [Operand::IdRef(lod0)]).unwrap()
    };
    let rgb = |b: &mut Builder, v: u32| b.vector_shuffle(v3f, None, v, v, [0, 1, 2]).unwrap();
    let clamp_i = |b: &mut Builder, v: u32, hi_: u32| b.ext_inst(i32t, None, glsl, 45, [Operand::IdRef(v), Operand::IdRef(zero_i), Operand::IdRef(hi_)]).unwrap();
    let xl = b.i_sub(i32t, None, xi, one_i).unwrap();
    let xl = clamp_i(&mut b, xl, wm1);
    let xr = b.i_add(i32t, None, xi, one_i).unwrap();
    let xr = clamp_i(&mut b, xr, wm1);
    let yu = b.i_sub(i32t, None, yi, one_i).unwrap();
    let yu = clamp_i(&mut b, yu, hm1);
    let yd = b.i_add(i32t, None, yi, one_i).unwrap();
    let yd = clamp_i(&mut b, yd, hm1);
    let e4 = fetch(&mut b, src, xi, yi);
    let e = rgb(&mut b, e4);
    let bn = fetch(&mut b, src, xi, yu);
    let bn = rgb(&mut b, bn);
    let dn = fetch(&mut b, src, xl, yi);
    let dn = rgb(&mut b, dn);
    let fn_ = fetch(&mut b, src, xr, yi);
    let fn_ = rgb(&mut b, fn_);
    let hn = fetch(&mut b, src, xi, yd);
    let hn = rgb(&mut b, hn);
    let fmin = |b: &mut Builder, a: u32, c: u32| b.ext_inst(v3f, None, glsl, 37, [Operand::IdRef(a), Operand::IdRef(c)]).unwrap();
    let fmax = |b: &mut Builder, a: u32, c: u32| b.ext_inst(v3f, None, glsl, 40, [Operand::IdRef(a), Operand::IdRef(c)]).unwrap();
    let splat = |b: &mut Builder, s: u32| b.composite_construct(v3f, None, [s, s, s]).unwrap();
    let m1 = fmin(&mut b, bn, dn);
    let m2 = fmin(&mut b, fn_, hn);
    let m3 = fmin(&mut b, m1, m2);
    let mn = fmin(&mut b, m3, e);
    let x1 = fmax(&mut b, bn, dn);
    let x2 = fmax(&mut b, fn_, hn);
    let x3 = fmax(&mut b, x1, x2);
    let mx = fmax(&mut b, x3, e);
    // amp = sqrt(clamp(min(mn, 1 - mx) / max(mx, 1/1024), 0, 1))
    let one_f = cf(&mut b, 1.0);
    let zero_f = cf(&mut b, 0.0);
    let one3 = splat(&mut b, one_f);
    let zero3 = splat(&mut b, zero_f);
    let tiny = cf(&mut b, 1.0 / 1024.0);
    let tiny3 = splat(&mut b, tiny);
    let inv = b.f_sub(v3f, None, one3, mx).unwrap();
    let lo = fmin(&mut b, mn, inv);
    let den = fmax(&mut b, mx, tiny3);
    let q = b.f_div(v3f, None, lo, den).unwrap();
    let q = b.ext_inst(v3f, None, glsl, 43, [Operand::IdRef(q), Operand::IdRef(zero3), Operand::IdRef(one3)]).unwrap();
    let amp = b.ext_inst(v3f, None, glsl, 31, [Operand::IdRef(q)]).unwrap();
    // peak = -1 / mix(8, 5, sharpness); weight = amp * peak
    let eight = cf(&mut b, 8.0);
    let five = cf(&mut b, 5.0);
    let s01 = b.ext_inst(f32t, None, glsl, 43, [Operand::IdRef(sharp), Operand::IdRef(zero_f), Operand::IdRef(one_f)]).unwrap();
    let lerp = b.ext_inst(f32t, None, glsl, 46, [Operand::IdRef(eight), Operand::IdRef(five), Operand::IdRef(s01)]).unwrap();
    let minus_one = cf(&mut b, -1.0);
    let peak = b.f_div(f32t, None, minus_one, lerp).unwrap();
    let peak3 = splat(&mut b, peak);
    let wgt = b.f_mul(v3f, None, amp, peak3).unwrap();
    // out = ((b + d + f + h) * weight + e) / (1 + 4 * weight)
    let s1 = b.f_add(v3f, None, bn, dn).unwrap();
    let s2 = b.f_add(v3f, None, fn_, hn).unwrap();
    let sum = b.f_add(v3f, None, s1, s2).unwrap();
    let num = b.f_mul(v3f, None, sum, wgt).unwrap();
    let num = b.f_add(v3f, None, num, e).unwrap();
    let four = cf(&mut b, 4.0);
    let four3 = splat(&mut b, four);
    let den = b.f_mul(v3f, None, wgt, four3).unwrap();
    let den = b.f_add(v3f, None, den, one3).unwrap();
    let cas = b.f_div(v3f, None, num, den).unwrap();
    let cas = b.ext_inst(v3f, None, glsl, 43, [Operand::IdRef(cas), Operand::IdRef(zero3), Operand::IdRef(one3)]).unwrap();
    let on = b.f_ord_greater_than(boolt, None, sharp, zero_f).unwrap();
    let bv3 = b.type_vector(boolt, 3);
    let on3 = b.composite_construct(bv3, None, [on, on, on]).unwrap();
    let out = b.select(v3f, None, on3, cas, e).unwrap();
    // The overlay: its texel where the pixel falls in its rectangle.
    let lx = b.i_sub(i32t, None, xi, ox).unwrap();
    let ly = b.i_sub(i32t, None, yi, oy).unwrap();
    let owi = b.bitcast(i32t, None, ow).unwrap();
    let ohi = b.bitcast(i32t, None, oh).unwrap();
    let a1 = b.s_greater_than_equal(boolt, None, lx, zero_i).unwrap();
    let a2 = b.s_less_than(boolt, None, lx, owi).unwrap();
    let a3 = b.s_greater_than_equal(boolt, None, ly, zero_i).unwrap();
    let a4 = b.s_less_than(boolt, None, ly, ohi).unwrap();
    let in1 = b.logical_and(boolt, None, a1, a2).unwrap();
    let in2 = b.logical_and(boolt, None, a3, a4).unwrap();
    let in_ovl = b.logical_and(boolt, None, in1, in2).unwrap();
    let owm1 = b.i_sub(i32t, None, owi, one_i).unwrap();
    let owm1 = b.ext_inst(i32t, None, glsl, 42, [Operand::IdRef(owm1), Operand::IdRef(zero_i)]).unwrap();
    let ohm1 = b.i_sub(i32t, None, ohi, one_i).unwrap();
    let ohm1 = b.ext_inst(i32t, None, glsl, 42, [Operand::IdRef(ohm1), Operand::IdRef(zero_i)]).unwrap();
    let lxc = clamp_i(&mut b, lx, owm1);
    let lyc = clamp_i(&mut b, ly, ohm1);
    let o = if table {
        let at = b.composite_construct(v2i, None, [lxc, lyc]).unwrap();
        let p = b.access_chain(p_img, None, ovl, [entry[2]]).unwrap();
        let im = b.load(img_t, None, p, None, []).unwrap();
        b.image_fetch(v4f, None, im, at, Some(spirv::ImageOperands::LOD), [Operand::IdRef(lod0)]).unwrap()
    } else {
        fetch(&mut b, ovl, lxc, lyc)
    };
    let orgb = rgb(&mut b, o);
    let oa = b.composite_extract(f32t, None, o, [3]).unwrap();
    let oa = b.f_mul(f32t, None, oa, opacity).unwrap();
    let oa = b.select(f32t, None, in_ovl, oa, zero_f).unwrap();
    let oa3 = splat(&mut b, oa);
    let out = b.ext_inst(v3f, None, glsl, 46, [Operand::IdRef(out), Operand::IdRef(orgb), Operand::IdRef(oa3)]).unwrap();
    let out = if hdr {
        // sRGB -> linear: c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055)^2.4.
        let k_lo = cf(&mut b, 0.04045);
        let k_lo3 = splat(&mut b, k_lo);
        let k1292 = cf(&mut b, 1.0 / 12.92);
        let k1292_3 = splat(&mut b, k1292);
        let k055 = cf(&mut b, 0.055);
        let k055_3 = splat(&mut b, k055);
        let k1055 = cf(&mut b, 1.0 / 1.055);
        let k1055_3 = splat(&mut b, k1055);
        let k24 = cf(&mut b, 2.4);
        let k24_3 = splat(&mut b, k24);
        let c = b.ext_inst(v3f, None, glsl, 43, [Operand::IdRef(out), Operand::IdRef(zero3), Operand::IdRef(one3)]).unwrap();
        let lo = b.f_mul(v3f, None, c, k1292_3).unwrap();
        let t = b.f_add(v3f, None, c, k055_3).unwrap();
        let t = b.f_mul(v3f, None, t, k1055_3).unwrap();
        let hi_ = b.ext_inst(v3f, None, glsl, 26, [Operand::IdRef(t), Operand::IdRef(k24_3)]).unwrap();
        let small = b.f_ord_less_than_equal(bv3, None, c, k_lo3).unwrap();
        let lin = b.select(v3f, None, small, lo, hi_).unwrap();
        // BT.709 -> BT.2020 (ITU-R BT.2087), rows.
        let row = |b: &mut Builder, k: [f32; 3]| -> u32 {
            let kk: Vec<u32> = k.iter().map(|&v| b.constant_bit32(f32t, v.to_bits())).collect();
            let kv = b.composite_construct(v3f, None, kk).unwrap();
            b.dot(f32t, None, lin, kv).unwrap()
        };
        let r2 = row(&mut b, [0.6274, 0.3293, 0.0433]);
        let g2 = row(&mut b, [0.0691, 0.9195, 0.0114]);
        let b2 = row(&mut b, [0.0164, 0.0880, 0.8956]);
        let rgb2020 = b.composite_construct(v3f, None, [r2, g2, b2]).unwrap();
        // Y = nits / 10000, the paper white `white` nits for 1.0.
        let k1e4 = cf(&mut b, 1.0 / 10000.0);
        let scale = b.f_mul(f32t, None, white, k1e4).unwrap();
        let scale3 = splat(&mut b, scale);
        let y = b.f_mul(v3f, None, rgb2020, scale3).unwrap();
        let y = b.ext_inst(v3f, None, glsl, 43, [Operand::IdRef(y), Operand::IdRef(zero3), Operand::IdRef(one3)]).unwrap();
        // PQ: ((c1 + c2 * Y^m1) / (1 + c3 * Y^m1))^m2.
        let m1 = cf(&mut b, 0.159_301_76);
        let m1_3 = splat(&mut b, m1);
        let m2 = cf(&mut b, 78.84375);
        let m2_3 = splat(&mut b, m2);
        let c1 = cf(&mut b, 0.8359375);
        let c1_3 = splat(&mut b, c1);
        let c2 = cf(&mut b, 18.851_562);
        let c2_3 = splat(&mut b, c2);
        let c3 = cf(&mut b, 18.6875);
        let c3_3 = splat(&mut b, c3);
        let ym = b.ext_inst(v3f, None, glsl, 26, [Operand::IdRef(y), Operand::IdRef(m1_3)]).unwrap();
        let num = b.f_mul(v3f, None, c2_3, ym).unwrap();
        let num = b.f_add(v3f, None, num, c1_3).unwrap();
        let den = b.f_mul(v3f, None, c3_3, ym).unwrap();
        let den = b.f_add(v3f, None, den, one3).unwrap();
        let q = b.f_div(v3f, None, num, den).unwrap();
        b.ext_inst(v3f, None, glsl, 26, [Operand::IdRef(q), Operand::IdRef(m2_3)]).unwrap()
    } else {
        let _ = white;
        out
    };
    let r = b.composite_extract(f32t, None, out, [0]).unwrap();
    let gg = b.composite_extract(f32t, None, out, [1]).unwrap();
    let bb = b.composite_extract(f32t, None, out, [2]).unwrap();
    let px = b.composite_construct(v4f, None, [r, gg, bb, one_f]).unwrap();
    let at = b.composite_construct(v2i, None, [xi, yi]).unwrap();
    let dst = if table { b.access_chain(p_st, None, dst, [entry[1]]).unwrap() } else { dst };
    let di = b.load(st_t, None, dst, None, []).unwrap();
    b.image_write(di, at, px, None, []).unwrap();
    let _ = cu;
    b.branch(merge).unwrap();
    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, func, "main", [gid]);
    b.execution_mode(func, ExecutionMode::LocalSize, [8, 8, 1]);
    b.module().assemble()
}

fn global(b: &mut Builder, ptr: u32, sc: StorageClass) -> u32 {
    let id = b.id();
    let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(ptr), Some(id), vec![Operand::StorageClass(sc)]);
    b.module_mut().types_global_values.push(inst);
    id
}

#[cfg(test)]
mod tests {
    #[test]
    fn remap_kernels_assemble() {
        for tile in [false, true] {
            let w = super::remap_cs(tile);
            assert_eq!(w[0], 0x0723_0203); // SPIR-V magic
            assert!(w.len() > 100);
            // SOTC_DUMP_KERNELS=<dir>: write the binaries for spirv-val.
            if let Ok(dir) = std::env::var("SOTC_DUMP_KERNELS") {
                let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/remap_{}.spv", if tile { "tile" } else { "detile" }), bytes).unwrap();
            }
        }
    }

    /// The binary parses back (well-formed instructions and operands) and has
    /// one GLCompute entry point whose blocks all end in a terminator.
    fn check_module(w: &[u32], name: &str) {
        let m = rspirv::dr::load_words(w).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(m.entry_points.len(), 1, "{name}");
        for f in &m.functions {
            for b in &f.blocks {
                let last = b.instructions.last().map(|i| i.class.opcode);
                assert!(matches!(last, Some(rspirv::spirv::Op::Return | rspirv::spirv::Op::Branch | rspirv::spirv::Op::BranchConditional)), "{name}: block without terminator");
            }
        }
    }

    #[test]
    fn dirty_copy_kernel_assembles() {
        let w = super::dirty_copy_cs();
        check_module(&w, "dirty_copy");
        if let Ok(dir) = std::env::var("SOTC_DUMP_KERNELS") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/dirty_copy.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn gather8_kernel_assembles() {
        let w = super::gather8_cs();
        check_module(&w, "gather8");
        if let Ok(dir) = std::env::var("SOTC_DUMP_KERNELS") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/gather8.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn depth_copy_kernel_assembles() {
        let w = super::depth_copy_cs();
        check_module(&w, "depth_copy");
        if let Ok(dir) = std::env::var("SOTC_DUMP_KERNELS") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/depth_copy.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn present_post_kernel_assembles() {
        for (w, name) in [(super::present_post_cs(), "present_post"), (super::present_post_hdr_cs(), "present_post_hdr"), (super::present_post_table_cs(), "present_post_table")] {
            assert_eq!(w[0], 0x0723_0203);
            check_module(&w, name);
            if let Ok(dir) = std::env::var("SOTC_DUMP_KERNELS") {
                let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/{name}.spv"), bytes).unwrap();
            }
        }
    }

    #[test]
    fn upscale_fixup_kernel_assembles() {
        let w = super::upscale_fixup_cs();
        assert_eq!(w[0], 0x0723_0203);
        check_module(&w, "upscale_fixup");
        if let Ok(dir) = std::env::var("SOTC_DUMP_KERNELS") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/upscale_fixup.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn meta_kernels_assemble() {
        for (name, w) in [("meta_probe", super::meta_probe_cs()), ("meta_expand", super::meta_expand_cs())] {
            assert_eq!(w[0], 0x0723_0203);
            assert!(w.len() > 100, "{name}");
            check_module(&w, name);
            if let Ok(dir) = std::env::var("SOTC_DUMP_KERNELS") {
                let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/{name}.spv"), bytes).unwrap();
            }
        }
    }

    #[test]
    fn indirect_args_kernel_assembles() {
        let w = super::indirect_args_cs();
        assert_eq!(w[0], 0x0723_0203);
        assert!(w.len() > 100);
        check_module(&w, "indirect_args");
        check_module(&super::indirect_draw_cs(), "indirect_draw");
        check_module(&super::remap_cs(false), "remap");
        if let Ok(dir) = std::env::var("SOTC_DUMP_KERNELS") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/indirect_args.spv"), bytes).unwrap();
            let bytes: Vec<u8> = super::indirect_draw_cs().iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/indirect_draw.spv"), bytes).unwrap();
        }
    }
}
