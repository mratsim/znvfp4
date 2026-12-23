#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"
cd "$repo_root"

BUILD_DIR="build"
BIN="$BUILD_DIR/bench_nvfp4_reader"
mkdir -p "$BUILD_DIR"

# Zig defaults to -march=native if you don't pass a target triple
zig build-exe -OReleaseFast \
  --dep transformers --dep tensors --dep safetensors --dep ring_buffers \
  -Mroot=pkgs/transformers/bench/bench_nvfp4_reader.zig \
  --dep tensors --dep safetensors --dep ring_buffers \
  -Mtransformers=pkgs/transformers/src/transformers.zig \
  -Mring_buffers=pkgs/ring_buffers/src/mpsc_ring_buffers.zig \
  -Msafetensors=pkgs/safetensors/src/safetensors.zig \
  -Mtensors=pkgs/tensors/src/tensors.zig \
  -femit-bin="$BIN"

"$BIN" "$@"
