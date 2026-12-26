//! Our functions in place of the game's: a jump at the start of each, and a way to the game's own where ours goes on with it.
//! The game's functions follow the System V calling convention, so ours are `extern "sysv64"`.
//!
//! Everything that depends on x86 is here. What is replaced by what stands in tables (`own!`), which a recompiler for other
//! processors can read as well. (From another port, its `native/patch.rs` and `modcode.rs`.)

use std::sync::atomic::{AtomicU64, Ordering::*};

/// One of the game's functions and ours.
pub struct Replace {
    /// Offset in the game's main module.
    pub at: u32,
    pub name: &'static str,
    pub ours: usize,
    /// Where the game's own can be called from (0 when it does nothing); None: it is replaced for good.
    pub own: Option<&'static AtomicU64>,
}

/// Puts the table's functions in; how many it were.
pub fn install(p: &mut crate::patch::Patcher, table: &[Replace]) -> usize {
    BASE.store(p.base, Release);
    let mut n = 0;
    for r in table {
        match one(p, r) {
            Ok(()) => n += 1,
            Err(e) => crate::error!("native: {} (+{:#x}) not replaced: {e}", r.name, r.at),
        }
    }
    n
}

fn one(p: &mut crate::patch::Patcher, r: &Replace) -> Result<(), String> {
    let o = r.at as usize;
    let ip = p.base + r.at as u64;
    let code = p.image[o..(o + 64).min(p.image.len())].to_vec();
    // (A function of a lone `ret`: they start at multiples of 16, the rest is padding.)
    let len = match r.own {
        Some(own) if code[0] != 0xC3 => {
            let (ins, len) = prologue(&code, ip)?;
            let at = p.next_trampoline();
            let thunk = thunk_code(&ins, ip + len as u64, at)?;
            p.emit_trampoline(&thunk).ok_or("no room near the game's code")?;
            own.store(at, Release);
            len
        }
        _ => 5,
    };
    let mut hop = HANDS_OVER.to_vec();
    hop.extend_from_slice(&(r.ours as u64).to_le_bytes());
    let hop = p.emit_trampoline(&hop).ok_or("no room near the game's code")?;
    let rel = i32::try_from(hop as i64 - (ip as i64 + 5)).map_err(|_| "out of reach")?;
    p.image[o] = 0xE9;
    p.image[o + 1..o + 5].copy_from_slice(&rel.to_le_bytes());
    for b in &mut p.image[o + 5..o + len] {
        *b = 0xCC;
    }
    Ok(())
}

/// Where the game's code goes over to ours: `vzeroupper`, then `jmp [rip]`, the address behind it. The game uses the wide registers in many functions and empties their upper halves in none: the
/// console's processor doesn't mind, nor does any other of AMD's. On Intel's every plain vector instruction behind such a function waits for the one before it, or costs some 70 steps at each
/// change from the one kind of code to the other: Windows' own code and the graphics driver's. Nobody hands anything on in those halves. (Found by another port, 514353c; this way of
/// it Another port's, 9c78d1e. 2026-12-26.)
const HANDS_OVER: [u8; 9] = [0xC5, 0xF8, 0x77, 0xFF, 0x25, 0, 0, 0, 0];

/// The call at `at` of the game's module, of its function `of`, goes to ours.
pub fn call(p: &mut crate::patch::Patcher, at: u32, of: u32, ours: u64) -> Result<(), String> {
    let o = at as usize;
    let there = p.image.get(o) == Some(&0xE8) && p.image.get(o + 1..o + 5).is_some_and(|b| i32::from_le_bytes(b.try_into().unwrap()) == of as i32 - (at as i32 + 5));
    if !there {
        return Err(format!("no call of +{of:#x} at +{at:#x}"));
    }
    let mut hop = HANDS_OVER.to_vec();
    hop.extend_from_slice(&ours.to_le_bytes());
    let hop = p.emit_trampoline(&hop).ok_or("no room near the game's code")?;
    let rel = i32::try_from(hop as i64 - (p.base as i64 + at as i64 + 5)).map_err(|_| "out of reach")?;
    p.image[o + 1..o + 5].copy_from_slice(&rel.to_le_bytes());
    Ok(())
}

/// Makes the code in [lo, hi) of the game's module use the word or pointer at `to` wherever it names `from`; how often it did.
pub fn redirect(p: &mut crate::patch::Patcher, lo: u32, hi: u32, from: u64, to: u64) -> usize {
    use iced_x86::{Decoder, DecoderOptions};
    let code = p.image[lo as usize..hi as usize].to_vec();
    let mut dec = Decoder::with_ip(64, &code, p.base + lo as u64, DecoderOptions::NONE);
    let mut n = 0;
    while dec.can_decode() {
        let i = dec.decode();
        if !i.is_invalid() && i.is_ip_rel_memory_operand() && i.ip_rel_memory_address() == p.base + from {
            let at = (i.ip() - p.base) as usize + dec.get_constant_offsets(&i).displacement_offset();
            let d = i32::from_le_bytes(p.image[at..at + 4].try_into().unwrap()) + (to as i64 - from as i64) as i32;
            p.image[at..at + 4].copy_from_slice(&d.to_le_bytes());
            n += 1;
        }
    }
    n
}

/// The first whole instructions of the function at `ip` (in `code`) that cover a jump (5 bytes), and their length.
fn prologue(code: &[u8], ip: u64) -> Result<(Vec<iced_x86::Instruction>, usize), String> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    let mut dec = Decoder::with_ip(64, code, ip, DecoderOptions::NONE);
    let (mut list, mut n) = (Vec::new(), 0usize);
    while n < 5 {
        if !dec.can_decode() {
            return Err("its first bytes run past the module".into());
        }
        let i = dec.decode();
        if i.is_invalid() {
            return Err("its first bytes are not valid instructions".into());
        }
        n += i.len();
        let ends = matches!(i.flow_control(), FlowControl::Return | FlowControl::UnconditionalBranch | FlowControl::IndirectBranch | FlowControl::Interrupt | FlowControl::Exception);
        list.push(i);
        if ends && n < 5 {
            return Err("the function is shorter than the jump".into());
        }
    }
    Ok((list, n))
}

/// The function's first instructions at `thunk_ip`, then a jump back.
fn thunk_code(prologue: &[iced_x86::Instruction], back: u64, thunk_ip: u64) -> Result<Vec<u8>, String> {
    use iced_x86::{BlockEncoder, BlockEncoderOptions, Code, Instruction, InstructionBlock};
    let mut list = prologue.to_vec();
    list.push(Instruction::with_branch(Code::Jmp_rel32_64, back).map_err(|e| e.to_string())?);
    let block = InstructionBlock::new(&list, thunk_ip);
    BlockEncoder::encode(64, block, BlockEncoderOptions::NONE).map(|r| r.code_buffer).map_err(|e| format!("its first instructions cannot be moved: {e}"))
}

/// # Safety
/// `a` is readable memory of the game.
#[inline]
pub unsafe fn rd<T: Copy>(a: u64) -> T {
    unsafe { std::ptr::read_unaligned(a as *const T) }
}
/// # Safety
/// `a` is memory of the game that may be written now.
#[inline]
pub unsafe fn wr<T: Copy>(a: u64, v: T) {
    unsafe { std::ptr::write_unaligned(a as *mut T, v) }
}

static BASE: AtomicU64 = AtomicU64::new(0);
/// Where the game's main module lies.
#[inline]
pub fn base() -> u64 {
    BASE.load(Relaxed)
}

/// The game's functions this call came through, innermost first, as offsets in the main module: the words on the stack that lie
/// behind a call. For finding one's way; some may be left over from earlier calls.
#[allow(dead_code)]
pub fn callers(most: usize) -> Vec<u64> {
    let mut here = 0u64;
    let at = std::ptr::addr_of_mut!(here) as u64;
    let (lo, hi) = (base(), base() + 0x159_0000);
    let mut l = Vec::new();
    // (As far as the stack's memory goes: a job's is small.)
    let top = {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain query of this process's memory.
        unsafe {
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as _, &mut m, std::mem::size_of_val(&m));
            m.BaseAddress as u64 + m.RegionSize as u64
        }
    };
    for i in 0..2048u64.min((top - at) / 8) {
        // SAFETY: this thread's stack, within its memory.
        let v: u64 = unsafe { rd(at + i * 8) };
        if v > lo + 8 && v < hi {
            // SAFETY: the game's code.
            let b: [u8; 7] = unsafe { rd(v - 7) };
            if b[2] == 0xE8 || b[5] == 0xFF || b[4] == 0xFF || b[1] == 0xFF || b[0] == 0x41 && b[1] == 0xFF || b[3] == 0x41 && b[4] == 0xFF {
                l.push(v - lo);
                if l.len() == most {
                    break;
                }
            }
        }
    }
    l
}

/// A table of the game's functions that ours stand in for: name, offset in the main module, signature, ours. Makes `table()`, and
/// `own::<name>()`, the game's own function, for those marked `also`.
macro_rules! own {
    ($($name:ident $(($also:ident))?: $at:literal, fn($($t:ty),*) $(-> $r:ty)?, $ours:path;)*) => {
        #[allow(non_upper_case_globals, dead_code)]
        mod own {
            #[allow(unused_imports)]
            use super::*;
            pub mod at {
                $(pub static $name: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);)*
            }
            $($crate::native::patch::own_one!([$($also)?] $name fn($($t),*) $(-> $r)?);)*
        }
        pub fn table() -> Vec<$crate::native::patch::Replace> {
            vec![$($crate::native::patch::Replace {
                at: $at,
                name: stringify!($name),
                ours: $ours as extern "sysv64" fn($($t),*) $(-> $r)? as usize,
                own: $crate::native::patch::own_place!([$($also)?] $name),
            }),*]
        }
    };
}
macro_rules! own_one {
    ([] $($rest:tt)*) => {};
    ([also] $name:ident fn($($t:ty),*) $(-> $r:ty)?) => {
        /// The game's own function; None where it does nothing.
        pub fn $name() -> Option<extern "sysv64" fn($($t),*) $(-> $r)?> {
            let a = at::$name.load(std::sync::atomic::Ordering::Acquire);
            // SAFETY: the thunk `patch` made for this function.
            (a != 0).then(|| unsafe { std::mem::transmute::<u64, extern "sysv64" fn($($t),*) $(-> $r)?>(a) })
        }
    };
}
macro_rules! own_place {
    ([] $name:ident) => { None };
    ([also] $name:ident) => { Some(&own::at::$name) };
}
pub(crate) use {own, own_one, own_place};
