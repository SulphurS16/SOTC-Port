//! The way back out of functions when something is thrown: from the tables a compiler leaves for it (DWARF, `.eh_frame`; the language's own, `.gcc_except_table`).

/// A module of the game: from, to, and where its table of frames stands (`.eh_frame_hdr`).
#[derive(Clone, Copy, Debug)]
pub struct Module {
    pub from: u64,
    pub to: u64,
    pub frames: u64,
}

/// A function's registers at some place of it, by their DWARF numbers: 0 rax, 1 rdx, 2 rcx, 3 rbx, 4 rsi, 5 rdi, 6 rbp, 7 rsp, 8 to 15, 16 where it goes on.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Registers(pub [u64; 17]);
const RSP: usize = 7;
const RIP: usize = 16;

struct Reader(u64);
impl Reader {
    // SAFETY (all of these): the tables of a loaded module, which end where they say.
    unsafe fn take<T: Copy>(&mut self) -> T {
        let v = unsafe { (self.0 as *const T).read_unaligned() };
        self.0 += size_of::<T>() as u64;
        v
    }
    unsafe fn uleb(&mut self) -> u64 {
        let (mut v, mut by) = (0u64, 0);
        loop {
            let b: u8 = unsafe { self.take() };
            if by < 64 {
                v |= ((b & 127) as u64) << by;
            }
            by += 7;
            if b & 128 == 0 {
                return v;
            }
        }
    }
    unsafe fn sleb(&mut self) -> i64 {
        let (mut v, mut by) = (0i64, 0);
        loop {
            let b: u8 = unsafe { self.take() };
            if by < 64 {
                v |= ((b & 127) as i64) << by;
            }
            by += 7;
            if b & 128 == 0 {
                return if by < 64 && b & 64 != 0 { v | -1i64 << by } else { v };
            }
        }
    }
    /// A pointer, written the way `how` says (`DW_EH_PE_*`); 0 is none.
    unsafe fn pointer(&mut self, how: u8, data: u64) -> u64 {
        if how == 0xFF {
            return 0;
        }
        unsafe {
            let at = self.0;
            let v = match how & 15 {
                0 | 4 | 12 => self.take::<u64>(),
                1 => self.uleb(),
                2 => self.take::<u16>() as u64,
                3 => self.take::<u32>() as u64,
                9 => self.sleb() as u64,
                10 => self.take::<i16>() as i64 as u64,
                _ => self.take::<i32>() as i64 as u64,
            };
            if v == 0 {
                return 0;
            }
            let v = match how & 0x70 {
                0x10 => v.wrapping_add(at),
                0x30 => v.wrapping_add(data),
                _ => v,
            };
            if how & 0x80 != 0 { *(v as *const u64) } else { v }
        }
    }
}

/// How a function's caller is found from it, and what the language keeps for it.
struct Entry {
    from: u64,
    code: u64,
    data: i64,
    back: usize,
    first: (u64, u64),
    then: (u64, u64),
    language: u64,
}
unsafe fn entry(m: &Module, at: u64) -> Option<Entry> {
    unsafe {
        // The sorted table: where functions begin, and their entries, both from the table's own beginning.
        let h = m.frames;
        let mut r = Reader(h);
        let [version, eh, count, table]: [u8; 4] = r.take();
        if version != 1 || table != 0x3B {
            return None;
        }
        r.pointer(eh, h);
        let n = r.pointer(count, h) as usize;
        let list = r.0 as *const [i32; 2];
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if h.wrapping_add_signed((*list.add(mid)).read(0)) <= at { lo = mid + 1 } else { hi = mid }
        }
        let f = h.wrapping_add_signed((*list.add(lo.checked_sub(1)?)).read(1));
        let mut r = Reader(f);
        let size: u32 = r.take();
        let end = r.0 + size as u64;
        let own = r.0;
        let mut c = Reader(own - r.take::<u32>() as u64);
        // The part that entries have in common.
        let common = c.0 + 4 + *(c.0 as *const u32) as u64;
        c.0 += 8;
        let _version: u8 = c.take();
        let words = c.0;
        while c.take::<u8>() != 0 {}
        let words = std::slice::from_raw_parts(words as *const u8, (c.0 - words - 1) as usize);
        let (code, data) = (c.uleb(), c.sleb());
        let back = c.uleb() as usize;
        let (mut how, mut lsda) = (0u8, 0xFFu8);
        if words.first() == Some(&b'z') {
            let n = c.uleb();
            let first = c.0 + n;
            for w in &words[1..] {
                match w {
                    b'R' => how = c.take(),
                    b'L' => lsda = c.take(),
                    b'P' => {
                        let e: u8 = c.take();
                        c.pointer(e & 0x7F, h);
                    }
                    _ => {}
                }
            }
            c.0 = first;
        }
        let from = r.pointer(how, h);
        let length = r.pointer(how & 15, h);
        if at < from || at >= from + length {
            return None;
        }
        let mut language = 0;
        if words.first() == Some(&b'z') {
            let n = r.uleb();
            let next = r.0 + n;
            if n != 0 {
                language = r.pointer(lsda, h);
            }
            r.0 = next;
        }
        Some(Entry { from, code, data, back, first: (c.0, common), then: (r.0, end), language })
    }
}
trait Pair {
    fn read(&self, i: usize) -> i64;
}
impl Pair for [i32; 2] {
    fn read(&self, i: usize) -> i64 {
        self[i] as i64
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kept {
    Same,
    /// So far from the frame's beginning; or that place itself.
    At(i64),
    Is(i64),
    In(usize),
    Unknown,
}
#[derive(Clone, Copy)]
struct Rules {
    base: (usize, i64),
    of: [Kept; 17],
}

/// One frame of a way back: the registers in it, and what is known about its function.
pub struct Frame {
    pub registers: Registers,
    /// Where its caller's stack begins: no other frame has the same.
    pub base: u64,
    pub from: u64,
    /// The language's table for it; 0: none.
    pub language: u64,
    before: Registers,
}
impl Frame {
    /// The function at whose place these registers stand (`call`: behind a call, as all but the first are).
    ///
    /// # Safety
    /// The registers are those of a running function of the game.
    pub unsafe fn of(module: fn(u64) -> Option<Module>, r: Registers) -> Option<Frame> {
        let at = r.0[RIP].checked_sub(1)?;
        let m = module(at)?;
        unsafe {
            let e = entry(&m, at)?;
            let mut rules = Rules { base: (RSP, 8), of: [Kept::Same; 17] };
            let first = rules;
            run(&e, e.first, &mut rules, &first, at)?;
            let first = rules;
            run(&e, e.then, &mut rules, &first, at)?;
            let base = r.0[rules.base.0].wrapping_add_signed(rules.base.1);
            let mut before = r;
            for (i, k) in rules.of.iter().enumerate() {
                match *k {
                    Kept::Same => {}
                    Kept::At(o) => before.0[i] = *(base.wrapping_add_signed(o) as *const u64),
                    Kept::Is(o) => before.0[i] = base.wrapping_add_signed(o),
                    Kept::In(j) => before.0[i] = r.0[j],
                    Kept::Unknown => before.0[i] = 0,
                }
            }
            before.0[RIP] = before.0[e.back];
            before.0[RSP] = base;
            Some(Frame { registers: r, base, from: e.from, language: e.language, before })
        }
    }
    /// The function that called this one.
    ///
    /// # Safety
    /// As `of`.
    pub unsafe fn caller(&self, module: fn(u64) -> Option<Module>) -> Option<Frame> {
        unsafe { Frame::of(module, self.before) }
    }
}

/// Follows a piece of the table up to the place `at`.
unsafe fn run(e: &Entry, (from, to): (u64, u64), rules: &mut Rules, first: &Rules, at: u64) -> Option<()> {
    let mut r = Reader(from);
    let mut here = e.from;
    let mut held: Vec<Rules> = Vec::new();
    unsafe {
        while r.0 < to {
            let op: u8 = r.take();
            let low = (op & 63) as usize;
            let mut to_place = None;
            match op >> 6 {
                1 => to_place = Some(here + low as u64 * e.code),
                2 => {
                    let o = r.uleb() as i64 * e.data;
                    *rules.of.get_mut(low)? = Kept::At(o);
                }
                3 => *rules.of.get_mut(low)? = *first.of.get(low)?,
                _ => match op {
                    0 => {}
                    1 => to_place = Some(r.take::<u64>()),
                    2 => to_place = Some(here + r.take::<u8>() as u64 * e.code),
                    3 => to_place = Some(here + r.take::<u16>() as u64 * e.code),
                    4 => to_place = Some(here + r.take::<u32>() as u64 * e.code),
                    5 => {
                        let (i, o) = (r.uleb() as usize, r.uleb() as i64 * e.data);
                        *rules.of.get_mut(i)? = Kept::At(o);
                    }
                    6 => {
                        let i = r.uleb() as usize;
                        *rules.of.get_mut(i)? = *first.of.get(i)?;
                    }
                    7 => *rules.of.get_mut(r.uleb() as usize)? = Kept::Unknown,
                    8 => *rules.of.get_mut(r.uleb() as usize)? = Kept::Same,
                    9 => {
                        let (i, j) = (r.uleb() as usize, r.uleb() as usize);
                        *rules.of.get_mut(i)? = Kept::In(j.min(16));
                    }
                    10 => held.push(*rules),
                    11 => *rules = held.pop()?,
                    12 => rules.base = (r.uleb() as usize, r.uleb() as i64),
                    13 => rules.base.0 = r.uleb() as usize,
                    14 => rules.base.1 = r.uleb() as i64,
                    0x11 => {
                        let (i, o) = (r.uleb() as usize, r.sleb() * e.data);
                        *rules.of.get_mut(i)? = Kept::At(o);
                    }
                    0x12 => rules.base = (r.uleb() as usize, r.sleb() * e.data),
                    0x13 => rules.base.1 = r.sleb() * e.data,
                    0x14 => {
                        let (i, o) = (r.uleb() as usize, r.uleb() as i64 * e.data);
                        *rules.of.get_mut(i)? = Kept::Is(o);
                    }
                    0x2E => _ = r.uleb(),
                    // (Expressions: only the stubs that lead to other modules have them, and nothing is thrown there.)
                    _ => return None,
                },
            }
            if let Some(p) = to_place {
                if p > at {
                    break;
                }
                here = p;
            }
            if rules.base.0 > 16 {
                return None;
            }
        }
    }
    Some(())
}

/// Where a function goes on when something thrown passes through it.
#[derive(Debug, PartialEq)]
pub enum Landing {
    /// Not here.
    None,
    /// It may not pass: the game ends.
    Never,
    /// To tidy up; then it goes on.
    Tidy(u64),
    /// It is caught there: the place, the number it is known by.
    Caught(u64, i64),
}
/// `fits` says whether what a `catch` takes (its type's description; 0: anything) is what was thrown.
///
/// # Safety
/// A frame's own table.
pub unsafe fn landing(f: &Frame, fits: &mut dyn FnMut(u64) -> bool) -> Landing {
    if f.language == 0 {
        return Landing::None;
    }
    unsafe {
        let mut r = Reader(f.language);
        let how: u8 = r.take();
        let start = if how == 0xFF { f.from } else { r.pointer(how, 0) };
        let type_how: u8 = r.take();
        let types = if type_how == 0xFF { 0 } else { r.uleb().wrapping_add(r.0) };
        let place: u8 = r.take();
        let length = r.uleb();
        let actions = r.0 + length;
        let at = f.registers.0[RIP] - 1 - f.from;
        while r.0 < actions {
            let (from, long, to) = (r.pointer(place & 15, 0), r.pointer(place & 15, 0), r.pointer(place & 15, 0));
            let action = r.uleb();
            if at < from {
                break;
            }
            if at >= from + long {
                continue;
            }
            if to == 0 {
                return Landing::None;
            }
            let pad = start + to;
            if action == 0 {
                return Landing::Tidy(pad);
            }
            let size = match type_how & 15 {
                2 | 10 => 2,
                3 | 11 => 4,
                _ => 8,
            };
            let kind = |i: i64| Reader(types - i as u64 * size).pointer(type_how, 0);
            let mut a = Reader(actions + action - 1);
            let mut tidy = false;
            loop {
                let filter = a.sleb();
                let here = a.0;
                let next = a.sleb();
                if filter == 0 {
                    tidy = true;
                } else if filter > 0 {
                    let k = kind(filter);
                    if k == 0 || fits(k) {
                        return Landing::Caught(pad, filter);
                    }
                } else {
                    // What the function says it may throw: caught there when this isn't among it.
                    let mut l = Reader(types + (-filter) as u64 - 1);
                    let mut among = false;
                    loop {
                        let i = l.uleb();
                        if i == 0 {
                            break;
                        }
                        among |= fits(kind(i as i64));
                    }
                    if !among {
                        return Landing::Caught(pad, filter);
                    }
                }
                if next == 0 {
                    break;
                }
                a.0 = here.wrapping_add_signed(next);
            }
            return if tidy { Landing::Tidy(pad) } else { Landing::None };
        }
        Landing::Never
    }
}

/// Goes on with these registers.
///
/// # Safety
/// They are those of a frame that is still there.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
pub unsafe extern "sysv64" fn go(r: *const Registers) -> ! {
    core::arch::naked_asm!(
        "mov rax, [rdi]",
        "mov rdx, [rdi + 8]",
        "mov rbx, [rdi + 24]",
        "mov rbp, [rdi + 48]",
        "mov r12, [rdi + 96]",
        "mov r13, [rdi + 104]",
        "mov r14, [rdi + 112]",
        "mov r15, [rdi + 120]",
        "mov rcx, [rdi + 128]",
        "mov rsp, [rdi + 56]",
        "jmp rcx",
    )
}
/// (Another processor's registers belong to whatever runs the game's code there: that step's work, PLAN.md, section 3.)
///
/// # Safety
/// As above.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "C" fn go(_: *const Registers) -> ! {
    crate::stop("go")
}
/// A function of the library's that begins a way back: `with_registers!(name => body)` gives `body` its caller's registers after its own three arguments.
#[macro_export]
macro_rules! with_registers {
    ($($name:ident => $to:path;)*) => { $(
        #[cfg(target_arch = "x86_64")]
        #[unsafe(naked)]
        pub unsafe extern "sysv64" fn $name() -> ! {
            core::arch::naked_asm!(
                "sub rsp, 152",
                "mov [rsp + 24], rbx",
                "mov [rsp + 48], rbp",
                "lea rax, [rsp + 160]",
                "mov [rsp + 56], rax",
                "mov [rsp + 96], r12",
                "mov [rsp + 104], r13",
                "mov [rsp + 112], r14",
                "mov [rsp + 120], r15",
                "mov rax, [rsp + 152]",
                "mov [rsp + 128], rax",
                "mov rcx, rsp",
                "call {to}",
                "ud2",
                to = sym $to,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        pub unsafe extern "C" fn $name() -> ! {
            $crate::stop(stringify!($name))
        }
    )* };
}
