fn main() {
    // Keep bottom-up allocations (heaps, stacks) in the low 4 GiB so the PS4 guest
    // address range (16 GiB .. 1 TiB) can be reserved at startup. Image ASLR stays on.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/HIGHENTROPYVA:NO");
    } else {
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-high-entropy-va");
    }

    // LibAtrac9 (MIT, third_party/libatrac9, unmodified): ATRAC9 decoding for
    // the title's Ngs2 sampler voices (src/hle/libs/atrac9.rs).
    let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = manifest.join("../../third_party/libatrac9/src");
    let mut b = cc::Build::new();
    b.include(&src).warnings(false).opt_level(2);
    let mut files: Vec<_> = std::fs::read_dir(&src)
        .expect("third_party/libatrac9/src")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "c"))
        .collect();
    files.sort();
    for f in &files {
        b.file(f);
    }
    println!("cargo:rerun-if-changed={}", src.display());
    b.compile("atrac9");
}
