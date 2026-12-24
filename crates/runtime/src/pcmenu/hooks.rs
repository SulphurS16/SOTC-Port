//! The title's Settings machinery extended to the PC menu's rows and pages
//! (docs/PC-SETTINGS.md). A row's SettingsItemConfig names its option by a hash,
//! which the option enum's loader (0x49f4f0) turns into the title's option number
//! by a compiled binary search; a page entry's ButtonConfig names its event the same
//! way (0x49e750). Unknown hashes leave the number unset. The detours give the PC
//! menu's hashes numbers of the port's own (`OPTION_BASE..`, `EVENT_BASE..`); the
//! Settings handler's event switch (0x4cd9d0) opens a PC page by its scene object's
//! name the way its own cases open "DisplaySettings"; the options' apply (0x558b20,
//! the game update thread) hands the PC options' values to the port.

use crate::patch::Patcher;

/// The port's option numbers (the title's run to 0x13x) and event numbers (its
/// events: 3..0x46).
pub const OPTION_BASE: u32 = 0x1000;
pub const EVENT_BASE: u32 = 0x1000;

/// Row id hash -> option number: `mov eax,[rbp-54h]; cmp eax,1F0396Fh` at the
/// search's entry; a hit stores the number at [[rbp-60h]+8] and goes on at the
/// property loop's next turn (0x4a190d).
const ROW_SEARCH: (u64, &[u8]) = (0x4a1807, &[0x8B, 0x45, 0xAC, 0x3D, 0x6F, 0x39, 0xF0, 0x01]);
const ROW_NEXT: u64 = 0x4a190d;
/// Entry event hash -> event number (ButtonConfig), the same shape.
const EVENT_SEARCH: (u64, &[u8]) = (0x49f2a3, &[0x8B, 0x45, 0xAC, 0x3D, 0x52, 0x93, 0xFE, 0x01]);
const EVENT_NEXT: u64 = 0x49f38d;
/// The event switch's head (`mov eax,[rbx+8]; add eax,-3`), its case for the
/// Display page past loading the name (rdx = the page's name, rbx = rbp-5a8h,
/// r8 = [[rbx+10h]+2054f0h]) and its default.
const EVENT_SWITCH: (u64, &[u8]) = (0x4cd9fc, &[0x8B, 0x43, 0x08, 0x83, 0xC0, 0xFD]);
/// The main menu's (0x4ad760, `HandleUIEvent`; `mov eax,[rbx+8]; add eax,-6`), and its default, which finds the stack's guard through rdx.
const MAIN_SWITCH: (u64, &[u8]) = (0x4ad78b, &[0x8B, 0x43, 0x08, 0x83, 0xC0, 0xFA]);
const MAIN_DEFAULT: u64 = 0x4ae4d4;
const GUARD: u64 = 0x15fe518;
const OPEN_PAGE: u64 = 0x4ce537;
const EVENT_DEFAULT: u64 = 0x4cf084;
/// The options' apply ({option, value} at rsi = rbx): `mov r12d,[rbx]; mov
/// r14d,[rbx+4]`; the port's options leave through the stack check and epilogue.
const APPLY: (u64, &[u8]) = (0x558b43, &[0x44, 0x8B, 0x23, 0x44, 0x8B, 0x73, 0x04]);
const APPLY_EXIT: u64 = 0x559652;
/// The Settings handler's data-source interface (vtable 0x15c18f0): slot 0
/// (0x4cbbb0) answers a row's text -- the message {sender, option at +8, payload,
/// has-value byte at +20h, value at +24h}; (text, dl = 1) -- from the string
/// table by key hash (0xa2eee0 on the localisation object at 0x32f4fe0); slot 1
/// (0x4cc3d0) its value: rax = value | minimum << 32, rdx = maximum | 1 << 32
/// (handled) -- Show Tutorials': value, 0..1. The row's widget (0x333070) steps
/// within them, wrapping when its row allows. Both detoured at their entry
/// (`push rbp; mov rbp,rsp; push r15`).
const TEXT: (u64, &[u8]) = (0x4cbbb0, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);
const VALUE: (u64, &[u8]) = (0x4cc3d0, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);
/// The next method (0x4ccbd0) sets a row's value -- the message's option at +8,
/// the value at +0Ch -- queueing the store's update and the game thread's apply
/// itself, but for options 0x150-0x250 only past its own cases: the port's rows
/// are answered at its entry (eax = 1, handled), on the UI's thread.
const SET_VALUE: (u64, &[u8]) = (0x4ccbd0, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);
/// A menu grid's per-frame draw (rdi = the grid): the pointer's grids
/// (`pointer.rs`).
const GRID_DRAW: (u64, &[u8]) = (0x3225e0, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);
const LOCALISATION: u64 = 0x32f4fe0;
const LOOKUP_TEXT: u64 = 0xa2eee0;
/// The text lookup's entry (rdi = the localisation object, esi = the key's
/// hash): `super::REDIRECTS` turns a hidden trophy's keys into its shown
/// texts' (every text of the title's goes through it, so the pairs are few).
const LOOKUP: (u64, &[u8]) = (LOOKUP_TEXT, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);

/// A text of the game's own by its key, in the language it is played in, up to what stands for a button's picture or a colour (between `#`s). On a thread of the game's.
pub fn game_text(key: &str) -> Option<String> {
    let base = crate::native::game();
    if base == 0 {
        return None;
    }
    // SAFETY: the object the game makes at its start, and its own lookup; the texts end in 0 and stay.
    let t = unsafe {
        let o = *((base + LOCALISATION) as *const u64);
        if o == 0 {
            return None;
        }
        let f: extern "sysv64" fn(u64, u32) -> u64 = std::mem::transmute(base + LOOKUP_TEXT);
        let p = f(o, bpdata::ctxt::fnv1a(key));
        // (Its answer: where the text lies, and how long it is; for a key it doesn't know, an empty one of its own.)
        let p = if p < 0x10000 { 0 } else { *(p as *const u64) };
        if p < 0x10000 {
            return None;
        }
        std::ffi::CStr::from_ptr(p as *const _).to_string_lossy().into_owned()
    };
    let t = t.split('#').next().unwrap_or("").trim().to_string();
    (!t.is_empty()).then_some(t)
}

extern "sysv64" fn option_for_hash(h: u32) -> i32 {
    super::option_for_hash(h).map_or(-1, |i| (OPTION_BASE + i) as i32)
}

extern "sysv64" fn event_for_hash(h: u32) -> i32 {
    super::event_for_hash(h).map_or(-1, |i| (EVENT_BASE + i) as i32)
}

/// The page an event opens: a NUL-terminated name, or 0 (the event does
/// something else, done here).
extern "sysv64" fn event_page(ev: u32) -> u64 {
    super::event(ev - EVENT_BASE)
}

extern "sysv64" fn apply_option(option: u32, value: u32) {
    super::apply(option - OPTION_BASE, value);
}

/// The key hash (FNV-1a, as the string tables) of a row's text: its value's,
/// the given one or the current; 0: none.
extern "sysv64" fn text_hash(option: u32, has: u32, value: u32) -> u32 {
    let i = option - OPTION_BASE;
    let v = if has & 0xFF != 0 { value } else { super::value(i) };
    super::value_key(i, v).map_or(0, bpdata::ctxt::fnv1a)
}

/// A row's value (slot 1's rax: the minimum, 0, above it; a read-only row's
/// minimum is its value, so the widget has nothing to step to).
extern "sysv64" fn int_value(option: u32) -> u64 {
    let i = option - OPTION_BASE;
    let v = super::value(i) as u64;
    if super::read_only(i) { v | v << 32 } else { v }
}

/// A row's largest value and the handled flag (slot 1's rdx).
extern "sysv64" fn int_range(option: u32) -> u64 {
    let i = option - OPTION_BASE;
    let max = if super::read_only(i) { super::value(i) } else { super::count(i).saturating_sub(1) };
    max as u64 | 1 << 32
}

extern "sysv64" fn set_value(option: u32, value: u32) {
    super::apply(option - OPTION_BASE, value);
}

type Asm = iced_x86::code_asm::CodeAssembler;

fn ef(e: iced_x86::IcedError) -> String {
    e.to_string()
}

/// `call f` with the stack aligned (rbx keeps the old rsp; rbx is saved).
pub(crate) fn call_aligned(a: &mut Asm, f: u64) -> Result<(), String> {
    use iced_x86::code_asm::*;
    a.push(rbx).map_err(ef)?;
    a.mov(rbx, rsp).map_err(ef)?;
    a.and(rsp, -16).map_err(ef)?;
    a.mov(rax, f).map_err(ef)?;
    a.call(rax).map_err(ef)?;
    a.mov(rsp, rbx).map_err(ef)?;
    a.pop(rbx).map_err(ef)?;
    Ok(())
}

fn jump_abs(a: &mut Asm, to: u64) -> Result<(), String> {
    use iced_x86::code_asm::*;
    a.mov(rax, to).map_err(ef)?;
    a.jmp(rax).map_err(ef)
}

/// The search detours (rows and events): the hash at [rbp-54h], the found
/// number into [[rbp-60h]+8], then `next`. Volatile registers are free there
/// (just after a call).
fn search_code(at: u64, f: u64, next: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = Asm::new(64).map_err(ef)?;
    let mut not_ours = a.create_label();
    a.mov(edi, dword_ptr(rbp - 0x54)).map_err(ef)?;
    call_aligned(&mut a, f)?;
    a.cmp(eax, -1).map_err(ef)?;
    a.je(not_ours).map_err(ef)?;
    a.mov(rcx, qword_ptr(rbp - 0x60)).map_err(ef)?;
    a.mov(dword_ptr(rcx + 8), eax).map_err(ef)?;
    jump_abs(&mut a, next)?;
    a.set_label(&mut not_ours).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// The event switch's detour (rbx = the message, rbp = the handler's frame).
fn event_code(at: u64, base: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = Asm::new(64).map_err(ef)?;
    let mut not_ours = a.create_label();
    let mut done = a.create_label();
    a.mov(eax, dword_ptr(rbx + 8)).map_err(ef)?;
    a.cmp(eax, EVENT_BASE as i32).map_err(ef)?;
    a.jb(not_ours).map_err(ef)?;
    a.cmp(eax, (EVENT_BASE + 0x100) as i32).map_err(ef)?;
    a.jae(not_ours).map_err(ef)?;
    a.mov(edi, eax).map_err(ef)?;
    call_aligned(&mut a, event_page as *const () as usize as u64)?;
    a.test(rax, rax).map_err(ef)?;
    a.jz(done).map_err(ef)?;
    a.mov(rdx, rax).map_err(ef)?;
    a.mov(rcx, qword_ptr(rbx + 0x10)).map_err(ef)?;
    a.mov(r8, qword_ptr(rcx + 0x2054F0)).map_err(ef)?;
    a.lea(rbx, qword_ptr(rbp - 0x5A8)).map_err(ef)?;
    jump_abs(&mut a, base + OPEN_PAGE)?;
    a.set_label(&mut done).map_err(ef)?;
    jump_abs(&mut a, base + EVENT_DEFAULT)?;
    a.set_label(&mut not_ours).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// One of the port's entries in the main menu was chosen.
extern "sysv64" fn main_event(ev: u32) {
    super::event(ev - EVENT_BASE);
}
fn main_code(at: u64, base: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = Asm::new(64).map_err(ef)?;
    let mut not_ours = a.create_label();
    a.mov(eax, dword_ptr(rbx + 8)).map_err(ef)?;
    a.cmp(eax, EVENT_BASE as i32).map_err(ef)?;
    a.jb(not_ours).map_err(ef)?;
    a.cmp(eax, (EVENT_BASE + 0x100) as i32).map_err(ef)?;
    a.jae(not_ours).map_err(ef)?;
    a.mov(edi, eax).map_err(ef)?;
    call_aligned(&mut a, main_event as *const () as usize as u64)?;
    a.mov(rdx, base + GUARD).map_err(ef)?;
    a.mov(rdx, qword_ptr(rdx)).map_err(ef)?;
    jump_abs(&mut a, base + MAIN_DEFAULT)?;
    a.set_label(&mut not_ours).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// The apply's detour (rbx = {option, value}); the title's options go on with
/// every register as it was.
fn apply_code(at: u64, base: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = Asm::new(64).map_err(ef)?;
    let mut not_ours = a.create_label();
    a.mov(eax, dword_ptr(rbx)).map_err(ef)?;
    a.cmp(eax, OPTION_BASE as i32).map_err(ef)?;
    a.jb(not_ours).map_err(ef)?;
    a.cmp(eax, (OPTION_BASE + 0x100) as i32).map_err(ef)?;
    a.jae(not_ours).map_err(ef)?;
    a.mov(edi, eax).map_err(ef)?;
    a.mov(esi, dword_ptr(rbx + 4)).map_err(ef)?;
    call_aligned(&mut a, apply_option as *const () as usize as u64)?;
    jump_abs(&mut a, base + APPLY_EXIT)?;
    a.set_label(&mut not_ours).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// Range test of [rsi+8] (the message's option) against the port's numbers.
fn ours_or(a: &mut Asm, not_ours: iced_x86::code_asm::CodeLabel) -> Result<(), String> {
    use iced_x86::code_asm::*;
    a.mov(eax, dword_ptr(rsi + 8)).map_err(ef)?;
    a.cmp(eax, OPTION_BASE as i32).map_err(ef)?;
    a.jb(not_ours).map_err(ef)?;
    a.cmp(eax, (OPTION_BASE + 0x100) as i32).map_err(ef)?;
    a.jae(not_ours).map_err(ef)
}

/// Slot 0's detour: the text of the port's rows.
fn text_code(at: u64, base: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = Asm::new(64).map_err(ef)?;
    let mut not_ours = a.create_label();
    let mut none = a.create_label();
    ours_or(&mut a, not_ours)?;
    a.mov(edi, eax).map_err(ef)?;
    a.movzx(edx, byte_ptr(rsi + 0x20)).map_err(ef)?;
    a.mov(ecx, dword_ptr(rsi + 0x24)).map_err(ef)?;
    a.mov(esi, edx).map_err(ef)?;
    a.mov(edx, ecx).map_err(ef)?;
    call_aligned(&mut a, text_hash as *const () as usize as u64)?;
    a.test(eax, eax).map_err(ef)?;
    a.jz(none).map_err(ef)?;
    a.mov(esi, eax).map_err(ef)?;
    a.mov(rdi, base + LOCALISATION).map_err(ef)?;
    a.mov(rdi, qword_ptr(rdi)).map_err(ef)?;
    call_aligned(&mut a, base + LOOKUP_TEXT)?;
    a.mov(dl, 1).map_err(ef)?;
    a.ret().map_err(ef)?;
    a.set_label(&mut none).map_err(ef)?;
    a.xor(eax, eax).map_err(ef)?;
    a.xor(edx, edx).map_err(ef)?;
    a.ret().map_err(ef)?;
    a.set_label(&mut not_ours).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// Slot 1's detour: the value and count of the port's rows.
fn value_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = Asm::new(64).map_err(ef)?;
    let mut not_ours = a.create_label();
    ours_or(&mut a, not_ours)?;
    a.push(r12).map_err(ef)?;
    a.push(r13).map_err(ef)?;
    a.mov(r12d, eax).map_err(ef)?;
    a.mov(edi, eax).map_err(ef)?;
    call_aligned(&mut a, int_range as *const () as usize as u64)?;
    a.mov(r13, rax).map_err(ef)?;
    a.mov(edi, r12d).map_err(ef)?;
    call_aligned(&mut a, int_value as *const () as usize as u64)?;
    a.mov(rdx, r13).map_err(ef)?;
    a.pop(r13).map_err(ef)?;
    a.pop(r12).map_err(ef)?;
    a.ret().map_err(ef)?;
    a.set_label(&mut not_ours).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// SetValue's detour: the port's rows' new values.
fn set_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = Asm::new(64).map_err(ef)?;
    let mut not_ours = a.create_label();
    ours_or(&mut a, not_ours)?;
    a.mov(ecx, dword_ptr(rsi + 0xC)).map_err(ef)?;
    a.mov(edi, eax).map_err(ef)?;
    a.mov(esi, ecx).map_err(ef)?;
    call_aligned(&mut a, set_value as *const () as usize as u64)?;
    a.mov(eax, 1).map_err(ef)?;
    a.ret().map_err(ef)?;
    a.set_label(&mut not_ours).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// The text lookup's detour: esi through the redirect pairs ([count], then
/// (from, to) u32 pairs). r10, r11 and the flags are free at a call.
fn lookup_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = Asm::new(64).map_err(ef)?;
    let mut next = a.create_label();
    let mut hit = a.create_label();
    let mut done = a.create_label();
    a.mov(r11, super::REDIRECTS.as_ptr() as u64).map_err(ef)?;
    a.mov(r10d, dword_ptr(r11)).map_err(ef)?;
    a.test(r10d, r10d).map_err(ef)?;
    a.jz(done).map_err(ef)?;
    a.set_label(&mut next).map_err(ef)?;
    a.cmp(esi, dword_ptr(r11 + 4)).map_err(ef)?;
    a.je(hit).map_err(ef)?;
    a.add(r11, 8).map_err(ef)?;
    a.dec(r10d).map_err(ef)?;
    a.jnz(next).map_err(ef)?;
    a.jmp(done).map_err(ef)?;
    a.set_label(&mut hit).map_err(ef)?;
    a.mov(esi, dword_ptr(r11 + 8)).map_err(ef)?;
    a.set_label(&mut done).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// The grid draw's detour: records the grid, every argument register kept.
fn grid_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = Asm::new(64).map_err(ef)?;
    for r in [rdi, rsi, rdx, rcx, r8, r9, r10, r11] {
        a.push(r).map_err(ef)?;
    }
    call_aligned(&mut a, super::pointer::grid_drawn as *const () as usize as u64)?;
    for r in [r11, r10, r9, r8, rcx, rdx, rsi, rdi] {
        a.pop(r).map_err(ef)?;
    }
    a.assemble(at).map_err(ef)
}

/// Installs the detours (title_patches::apply, the main module at load).
pub fn install(p: &mut Patcher) -> Result<(), String> {
    let base = p.base;
    p.detour(ROW_SEARCH.0, ROW_SEARCH.1, |t| search_code(t, option_for_hash as *const () as usize as u64, base + ROW_NEXT))?;
    p.detour(EVENT_SEARCH.0, EVENT_SEARCH.1, |t| search_code(t, event_for_hash as *const () as usize as u64, base + EVENT_NEXT))?;
    p.detour(EVENT_SWITCH.0, EVENT_SWITCH.1, |t| event_code(t, base))?;
    p.detour(MAIN_SWITCH.0, MAIN_SWITCH.1, |t| main_code(t, base))?;
    p.detour(APPLY.0, APPLY.1, |t| apply_code(t, base))?;
    p.detour(TEXT.0, TEXT.1, |t| text_code(t, base))?;
    p.detour(VALUE.0, VALUE.1, value_code)?;
    p.detour(SET_VALUE.0, SET_VALUE.1, set_code)?;
    p.detour(GRID_DRAW.0, GRID_DRAW.1, grid_code)?;
    p.detour(LOOKUP.0, LOOKUP.1, lookup_code)?;
    Ok(())
}
