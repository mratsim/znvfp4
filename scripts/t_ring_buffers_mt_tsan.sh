#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"
cd "$repo_root"

zig test -fsanitize-thread --dep ring_buffers -Mroot=pkgs/ring_buffers/tests/t_ring_buffers_mt.zig -Mring_buffers=pkgs/ring_buffers/src/mpsc_ring_buffers.zig
