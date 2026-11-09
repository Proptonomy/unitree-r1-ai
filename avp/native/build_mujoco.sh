#!/bin/bash
# MuJoCo's physics engine as a static library for the Vision Pro, its simulator and this Mac, outside the repo.
#
#   avp/native/build_mujoco.sh            all three slices, into ~/.cache/r1ai/avp_native/lib/<slice>/libmujoco_engine.a
#
# Upstream ships no visionOS or iOS build (only Linux, macOS and Windows assets on the 3.17.0 release), and its CMake build makes a
# shared library with OpenGL rendering and a dozen fetched dependencies, none of which the app needs. All of those
# dependencies but one (tinyxml2, qhull, lodepng, tinyobjloader, marching cubes, miniz) belong to the XML and mesh compiler in src/user
# and src/xml. The app never compiles a model: it loads a .mjb made on the Mac (tools/export_assets.py), so only src/engine is built,
# with libccd, which its convex collisions use. Downloads about 13 MB (sparse, shallow clones, no history and no test models).
set -euo pipefail
VERSION=3.17.0
CCD_SHA=7931e764a19ef6b21b443376c699bbc9c6d4fba8    # MUJOCO_DEP_VERSION_ccd in MuJoCo's cmake/MujocoDependencies.cmake
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HOME/.cache/r1ai/avp_native"
SRC="$ROOT/mujoco"
OUT="$ROOT/lib"
mkdir -p "$ROOT" "$OUT"
if [ ! -d "$SRC" ]; then
  git clone -q --depth 1 --branch "$VERSION" --filter=blob:none --sparse https://github.com/google-deepmind/mujoco "$SRC"
  git -C "$SRC" sparse-checkout set src include cmake plugin
fi
CCD="$ROOT/deps/ccd"
if [ ! -d "$CCD/.git" ]; then
  mkdir -p "$CCD"
  git -C "$CCD" init -q
  git -C "$CCD" remote add origin https://github.com/danfis/libccd.git
  git -C "$CCD" fetch -q --depth 1 origin "$CCD_SHA"
  git -C "$CCD" checkout -q FETCH_HEAD
fi
printf '#ifndef __CCD_CONFIG_H__\n#define __CCD_CONFIG_H__\n#define CCD_DOUBLE\n#endif\n' > "$CCD/src/ccd/config.h"    # as MuJoCo's: double precision
[ "$(git -C "$SRC" describe --tags 2>/dev/null || true)" = "$VERSION" ] || echo "warning: $SRC is not at $VERSION" >&2

JOBS="$(sysctl -n hw.ncpu)"
# As upstream's CMake compiles the library (cmake/MujocoOptions.cmake, CMakeLists.txt), minus AVX (x86) and the warnings. No -ffast-math
# there or here: the point of this port is that the Mac's Python and the headset step the same model the same way.
CFLAGS_COMMON=(-O3 -fno-strict-aliasing -D_GNU_SOURCE -DCCD_STATIC_DEFINE -DMUJOCO_DLL_EXPORTS -fvisibility=hidden -I"$SRC/include" -I"$SRC/src" -I"$CCD/src" -w)

build_slice() {
  local slice="$1" sdk="$2" target="$3"
  local dir="$OUT/$slice" objs="$OUT/$slice/obj"
  mkdir -p "$objs"
  local sysroot; sysroot="$(xcrun --sdk "$sdk" --show-sdk-path)"
  local cc; cc="$(xcrun --sdk "$sdk" --find clang)"
  local files=("$SRC"/src/engine/*.c "$SRC"/src/engine/*.cc)
  files+=("$HERE/mujoco_stubs.c" "$CCD"/src/ccd.c "$CCD"/src/mpr.c "$CCD"/src/polytope.c "$CCD"/src/support.c "$CCD"/src/vec3.c)
  printf '%s\n' "${files[@]}" | xargs -P "$JOBS" -I{} bash -c '
    f="$1"; shift; cc="$1"; shift; o="$1/$(basename "$f").o"; shift
    if [ "$o" -nt "$f" ]; then exit 0; fi
    case "$f" in *.cc) std=(-std=c++20 -fexceptions);; *) std=(-std=c11);; esac
    "$cc" "${std[@]}" "$@" -c "$f" -o "$o"
  ' _ {} "$cc" "$objs" -target "$target" -isysroot "$sysroot" "${CFLAGS_COMMON[@]}"
  rm -f "$dir/libmujoco_engine.a"
  xcrun libtool -static -o "$dir/libmujoco_engine.a" "$objs"/*.o 2>/dev/null
  echo "$slice: $(du -h "$dir/libmujoco_engine.a" | cut -f1)"
}

build_slice xros xros arm64-apple-xros26.0
build_slice xrsimulator xrsimulator arm64-apple-xros26.0-simulator
build_slice macos macosx arm64-apple-macos26.0
rm -rf "$ROOT/include"; mkdir -p "$ROOT/include"; cp -R "$SRC/include/mujoco" "$ROOT/include/"
