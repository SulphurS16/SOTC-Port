//! Back to an earlier place in the program, however deep it has gone since.

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, setjmp, longjmp);
}

// (The place's 96 bytes: where to go on, rbx, the stack, rbp, r12 to r15, how numbers are rounded.)

/// Keeps the place it is called at, and gives 0; what `longjmp` was given when it comes back here.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
pub unsafe extern "sysv64" fn setjmp(place: *mut [u64; 12]) -> i32 {
    core::arch::naked_asm!(
        "mov rax, [rsp]",
        "mov [rdi], rax",
        "lea rax, [rsp + 8]",
        "mov [rdi + 8], rbx",
        "mov [rdi + 16], rax",
        "mov [rdi + 24], rbp",
        "mov [rdi + 32], r12",
        "mov [rdi + 40], r13",
        "mov [rdi + 48], r14",
        "mov [rdi + 56], r15",
        "fnstcw [rdi + 64]",
        "stmxcsr [rdi + 68]",
        "xor eax, eax",
        "ret",
    )
}
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
pub unsafe extern "sysv64" fn longjmp(place: *const [u64; 12], value: i32) -> ! {
    core::arch::naked_asm!(
        "mov eax, esi",
        "test eax, eax",
        "jne 2f",
        "inc eax",
        "2:",
        "mov rbx, [rdi + 8]",
        "mov rbp, [rdi + 24]",
        "mov r12, [rdi + 32]",
        "mov r13, [rdi + 40]",
        "mov r14, [rdi + 48]",
        "mov r15, [rdi + 56]",
        "fldcw [rdi + 64]",
        "ldmxcsr [rdi + 68]",
        "mov rsp, [rdi + 16]",
        "jmp [rdi]",
    )
}
// (Elsewhere the game's code comes translated, and so does its way back.)
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "C" fn setjmp(_: *mut [u64; 12]) -> i32 {
    0
}
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "C" fn longjmp(_: *const [u64; 12], _: i32) -> ! {
    crate::stop("longjmp")
}
