#!/usr/bin/env bash
# Build the optional Rust kernels (native/r1map) for r1ai.native.
#   scripts/build_native.sh          # this machine, into src/r1ai/_native/ (where r1ai.native finds it)
#   scripts/build_native.sh robot    # the robot (aarch64 Linux, glibc 2.31 like its Ubuntu 20.04), in Docker:
#                                    # src/r1ai/_native/libr1map-robot.so; on the robot set R1AI_NATIVE_LIB to its path
set -euo pipefail
cd "$(dirname "$0")/../native/r1map"
out=../../src/r1ai/_native
mkdir -p "$out"
if [ "${1:-}" = "robot" ]; then
  # Debian bullseye has glibc 2.31: a library linked there also loads on the robot's older system
  docker run --rm --platform linux/arm64 -v "$PWD":/src -w /src -e CARGO_TARGET_DIR=/src/target-linux \
    rust:1.84-bullseye cargo build --release
  cp target-linux/release/libr1map.so "$out/libr1map-robot.so"
  echo "built $out/libr1map-robot.so"
else
  export PATH="$HOME/.cargo/bin:$PATH"  # rustup's toolchain first (a Homebrew rustc can break on an LLVM upgrade)
  cargo build --release
  for f in target/release/libr1map.dylib target/release/libr1map.so; do [ -f "$f" ] && cp "$f" "$out/"; done
  echo "built into $out"
fi
