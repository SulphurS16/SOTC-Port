//! The title's own developer console (`con` control command): console
//! commands such as `setPlayerPos <x> <y> <z>`, `printPlayerPos` or
//! `shadow_jumpToBoss <n>` run by the title's console code, and console
//! variables set with `<name> <value>`.
//!
//! The retail build has no console UI, and its automation system, whose
//! conCommand handler (eboot 0x3C9C80) runs a command text, is only partly
//! constructed: the handler's log list is never initialised, so calling it
//! crashed (run 20261023-183103). A small native shim calls instead the
//! three functions that handler uses for a plain command: the command
//! object's constructor (0x1D9C0), its parser (0x1DAD0: name and arguments
//! from the title's string type, `{data, len, capacity, refcount block}`,
//! which it copies when the block pointer is null; false when there is
//! nothing to run) and
//! its execution through the console system (0x1DFF0: looks the name up,
//! runs the command or sets the variable, and reports an unknown name in the
//! title log). It then frees what the parser allocated, as the handler does
//! (0x170C0 for an argument list that outgrew its inline storage, 0xF590 for
//! the string). The shim is called through `exception::request_call` at the
//! first instruction of 0x79EC10, which the game update thread runs every
//! frame of gameplay (none at the menus); its result is logged with the
//! call ("returned rax=..": the execution's status, -1 when nothing parsed).

use std::sync::OnceLock;

const CTOR: u64 = 0x1D9C0;
const PARSE: u64 = 0x1DAD0;
const EXEC: u64 = 0x1DFF0;
const FREE: u64 = 0x170C0;
const STRING_DTOR: u64 = 0xF590;
const HOOK: u64 = 0x79EC10;

/// The shim at the page's start, the string object at STRING, the text
/// after it.
const STRING: u64 = 0x800;
const MAX_TEXT: usize = 0x700;

static PAGE: OnceLock<u64> = OnceLock::new();

/// `shim(string)`: x86-64 code calling the console functions at `base +` their
/// offsets (System V, a 32-byte aligned frame holding the command object).
fn shim(base: u64) -> Vec<u8> {
    let mut c: Vec<u8> = Vec::new();
    let call = |c: &mut Vec<u8>, f: u64| {
        c.extend([0x48, 0xB8]); // mov rax, imm64
        c.extend((base + f).to_le_bytes());
        c.extend([0xFF, 0xD0]); // call rax
    };
    c.extend([0x55, 0x48, 0x89, 0xE5, 0x53, 0x41, 0x54]); // push rbp; mov rbp,rsp; push rbx; push r12
    c.extend([0x48, 0x81, 0xEC, 0x00, 0x02, 0x00, 0x00]); // sub rsp,0x200
    c.extend([0x48, 0x83, 0xE4, 0xE0]); // and rsp,-32
    c.extend([0x49, 0x89, 0xFC]); // mov r12,rdi (the string)
    c.extend([0x48, 0x8D, 0x5C, 0x24, 0x40]); // lea rbx,[rsp+0x40] (the command object)
    c.extend([0x48, 0x89, 0xDF]); // mov rdi,rbx
    call(&mut c, CTOR);
    c.extend([0x48, 0x89, 0xDF, 0x4C, 0x89, 0xE6]); // mov rdi,rbx; mov rsi,r12
    call(&mut c, PARSE);
    c.extend([0x84, 0xC0, 0x74, 0x00]); // test al,al; je skip
    let je_skip = c.len() - 1;
    c.extend([0x48, 0x89, 0xDF]); // mov rdi,rbx
    call(&mut c, EXEC);
    c.extend([0x49, 0x89, 0xC4, 0xEB, 0x00]); // mov r12,rax; jmp cleanup
    let jmp_cleanup = c.len() - 1;
    c[je_skip] = (c.len() - (je_skip + 1)) as u8;
    c.extend([0x49, 0xC7, 0xC4, 0xFF, 0xFF, 0xFF, 0xFF]); // skip: mov r12,-1
    c[jmp_cleanup] = (c.len() - (jmp_cleanup + 1)) as u8;
    c.extend([0x48, 0x8B, 0x7B, 0x30, 0x48, 0x85, 0xFF, 0x74, 0x00]); // cleanup: mov rdi,[rbx+0x30]; test rdi,rdi; je done
    let je_done1 = c.len() - 1;
    c.extend([0x48, 0x39, 0x7B, 0x50, 0x74, 0x00]); // cmp [rbx+0x50],rdi; je done
    let je_done2 = c.len() - 1;
    call(&mut c, FREE);
    c[je_done1] = (c.len() - (je_done1 + 1)) as u8;
    c[je_done2] = (c.len() - (je_done2 + 1)) as u8;
    c.extend([0x48, 0x8D, 0x7B, 0x08]); // done: lea rdi,[rbx+8]
    call(&mut c, STRING_DTOR);
    c.extend([0x4C, 0x89, 0xE0]); // mov rax,r12
    c.extend([0x48, 0x8D, 0x65, 0xF0, 0x41, 0x5C, 0x5B, 0x5D, 0xC3]); // lea rsp,[rbp-16]; pop r12; pop rbx; pop rbp; ret
    c
}

/// Runs the console command `text` now on this thread -- a title thread the
/// console may run on (the game update thread: the PC menu's apply, which
/// runs there) -- through a shim page of its own. Returns the execution's
/// status (-1: nothing parsed).
pub fn run_now(text: &str) -> Result<i64, String> {
    static NOW: parking_lot::Mutex<u64> = parking_lot::Mutex::new(0);
    let m = crate::loader::main_module().ok_or("no main module")?;
    if text.is_empty() || text.len() > MAX_TEXT {
        return Err(format!("the command must have 1-{MAX_TEXT} bytes"));
    }
    let mut page = NOW.lock();
    if *page == 0 {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        *page = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as u64 };
        if *page == 0 {
            return Err("no page for the shim".into());
        }
        let code = shim(m.base);
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), *page as *mut u8, code.len()) };
    }
    let p = *page;
    // SAFETY: the page is ours (4096 bytes), used under the lock.
    unsafe {
        let data = p + STRING + 32;
        std::ptr::copy_nonoverlapping(text.as_ptr(), data as *mut u8, text.len());
        *((data + text.len() as u64) as *mut u8) = 0;
        let string = (p + STRING) as *mut u64;
        *string = data;
        *string.add(1) = text.len() as u64;
        *string.add(2) = 0;
        *string.add(3) = 0;
        Ok(crate::hle::call_guest(p, &[p + STRING]) as i64)
    }
}

/// Arms the console command `text` (see the module docs).
pub fn run(text: &str) -> Result<(), String> {
    let m = crate::loader::main_module().ok_or("no main module")?;
    if text.is_empty() || text.len() > MAX_TEXT {
        return Err(format!("the command must have 1-{MAX_TEXT} bytes"));
    }
    if crate::exception::call_pending() {
        return Err("an injected call is still pending".into());
    }
    let page = *PAGE.get_or_init(|| unsafe {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as u64
    });
    if page == 0 {
        return Err("no page for the shim".into());
    }
    let code = shim(m.base);
    // SAFETY: the page is ours, 4096 bytes; nothing runs the shim or reads
    // the text while no call is pending (checked above; control commands
    // are handled one at a time).
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
        let data = page + STRING + 32;
        std::ptr::copy_nonoverlapping(text.as_ptr(), data as *mut u8, text.len());
        *((data + text.len() as u64) as *mut u8) = 0;
        let string = (page + STRING) as *mut u64;
        *string = data;
        *string.add(1) = text.len() as u64;
        *string.add(2) = 0;
        *string.add(3) = 0;
    }
    crate::exception::request_call(m.base + HOOK, page, &[page + STRING], m.base)
}

#[cfg(test)]
mod tests {
    use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic::*, OpKind};

    #[test]
    fn shim_decodes_as_intended() {
        let base = 0x10_0000_0000;
        let code = super::shim(base);
        let mut d = Decoder::with_ip(64, &code, 0, DecoderOptions::NONE);
        let mut ins = Instruction::default();
        let mut list = Vec::new();
        while d.can_decode() {
            d.decode_out(&mut ins);
            assert!(!ins.is_invalid(), "undecodable at {:#x}", ins.ip());
            list.push(ins);
        }
        let mnemonics: Vec<_> = list.iter().map(|i| i.mnemonic()).collect();
        assert_eq!(
            mnemonics,
            [
                Push, Mov, Push, Push, Sub, And, Mov, Lea, Mov, Mov, Call, Mov, Mov, Mov, Call, Test, Je, Mov, Mov, Call, Mov, Jmp, Mov, Mov,
                Test, Je, Cmp, Je, Mov, Call, Lea, Mov, Call, Mov, Lea, Pop, Pop, Pop, Ret
            ]
        );
        // The functions called, in order.
        let targets: Vec<u64> = list.iter().filter(|i| i.op1_kind() == OpKind::Immediate64).map(|i| i.immediate64() - base).collect();
        assert_eq!(targets, [super::CTOR, super::PARSE, super::EXEC, super::FREE, super::STRING_DTOR]);
        // Branches: a failed parse skips the execution (to `mov r12,-1`),
        // the execution's result jumps over that to the cleanup, and both
        // tests of the argument list go to the string's destructor.
        let at = |k: usize| list[k].ip();
        assert_eq!(list[16].near_branch_target(), at(22));
        assert_eq!(list[21].near_branch_target(), at(23));
        assert_eq!(list[25].near_branch_target(), at(30));
        assert_eq!(list[27].near_branch_target(), at(30));
    }
}
