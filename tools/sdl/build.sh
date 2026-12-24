#!/usr/bin/env bash
# Builds SDL 3's library from SDL's official source release into local/sdl3/out, and puts it beside the programs built (target/release, target/quick).
# The port loads it when it starts (crates/sdl); a download has it beside sotc.
#   tools/sdl/build.sh <SDL3-3.4.22.tar.gz>     (github.com/libsdl-org/SDL/releases, release-3.4.22; its SHA-256 is checked)
# Needs CMake (4.4.3 here) and Ninja (1.13.2) on PATH, or CMAKE= and NINJA=; on Windows Visual Studio's C compiler (VCVARS=<its vcvars64.bat>, else the Build Tools'
# usual place). Elsewhere the system's C compiler.
set -e
cd "$(dirname "$0")/../.."
src=${1:?SDL3-3.4.22.tar.gz, the official source release}; want=60311d7eb782ba4db8dcf29c01c25e04071973a464a31dd96016dcdbe3ec9427
[ "$(sha256sum "$src" | cut -d' ' -f1)" = "$want" ] || { echo "$src is not SDL 3.4.22's release (SHA-256)" >&2; exit 1; }
out=local/sdl3; rm -rf "$out/src" "$out/build"; mkdir -p "$out/src" "$out/out"
tar -xzf "$src" -C "$out/src"
CMAKE=${CMAKE:-cmake}; NINJA=${NINJA:-ninja}
flags="-S $out/src/SDL3-3.4.22 -B $out/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSDL_SHARED=ON -DSDL_STATIC=OFF -DSDL_TEST_LIBRARY=OFF -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF"
case "$(uname -s)" in
MINGW* | MSYS* | CYGWIN*)
    vc=${VCVARS:-C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat}
    # (/d1trimfile, and -ffile-prefix-map elsewhere: SDL's assertions name their files without this PC's folders.
    # MultiThreaded: Microsoft's runtime library inside, since not every PC has it.)
    printf '@call "%s" >nul\r\n@"%s" %s -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded -DCMAKE_C_FLAGS="/DWIN32 /D_WINDOWS /d1trimfile:'"$(cygpath -w "$PWD/$out/src" | sed 's/\\/\\\\/g')"'" -DCMAKE_MAKE_PROGRAM="%s" || exit /b 1\r\n@"%s" -C %s || exit /b 1\r\n' "$(cygpath -w "$vc")" "$(cygpath -w "$(command -v "$CMAKE")")" "$flags" "$(cygpath -m "$(command -v "$NINJA")")" "$(cygpath -w "$(command -v "$NINJA")")" "$out/build" > "$out/build.cmd"
    cmd //c "$(cygpath -w "$out/build.cmd")"
    lib=SDL3.dll ;;
Darwin) "$CMAKE" $flags -DCMAKE_C_FLAGS="-ffile-prefix-map=$PWD/$out/src=" -DCMAKE_MAKE_PROGRAM="$NINJA" && "$NINJA" -C "$out/build"; lib=libSDL3.0.dylib ;;
*) "$CMAKE" $flags -DCMAKE_C_FLAGS="-ffile-prefix-map=$PWD/$out/src=" -DCMAKE_MAKE_PROGRAM="$NINJA" && "$NINJA" -C "$out/build"; lib=libSDL3.so.0 ;;
esac
cp -L "$out/build/$lib" "$out/out/$lib"
for d in target/release target/quick; do [ -d "$d" ] && cp "$out/out/$lib" "$d/"; done
echo "$out/out/$lib"
