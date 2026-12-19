#!/usr/bin/bash
#
# Usage: scripts/compile_and_run.sh <source.zig> [args...]

set -euo pipefail

SOURCE="${1:?Usage: $0 <source.zig> [args...]}"
shift

BUILD_DIR="build"
BIN="$BUILD_DIR/$(basename "$SOURCE" .zig)"

mkdir -p "$BUILD_DIR"
zig build-exe "$SOURCE" -OReleaseFast -femit-bin="$BIN"
"$BIN" "$@"
