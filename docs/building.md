# Building from source

[Back to the main page](../README.md)

You need Windows, [Rust](https://rustup.rs) 1.96 or newer and the C++ build tools of Visual Studio 2022.

```
cargo build --release -p sotc -p sotc-launcher
```

The programs are then in `target/release`. They also need these files beside them. Take them from the [latest release](https://github.com/SulphurS16/SOTC-Port/releases/latest) or build them yourself.

| File | What it is |
| --- | --- |
| `SDL3.dll` | SDL 3.4.22, built from its [own sources](https://github.com/libsdl-org/SDL/releases/tag/release-3.4.22) with `tools/sdl/build.sh`, CMake and Ninja |
| `upscalers` | AMD's and Intel's libraries for FSR and XeSS, from the makers' own SDKs |

A build of your own keeps its settings and saves in the folder `local` of the sources.

## As the releases are built

The programs in the download are built like this, in PowerShell. The game's program needs a processor with AVX. The launcher doesn't, so it can say so.

```powershell
$env:SOTC_RELEASE_BUILD = "1"
$env:RUSTFLAGS = "-C target-feature=+crt-static,+avx -C target-cpu=x86-64-v2"
cargo build --locked --profile dist -p sotc
$env:RUSTFLAGS = "-C target-feature=+crt-static"
cargo build --locked --profile dist -p sotc-launcher
```

They are then in `target/dist`, and keep settings and saves in `%APPDATA%\SOTC`.

No game files, game code or keys are in the sources or needed to build them.
