#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"
cd "$repo_root"

hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir MODELS/Muse-Glimmer-1.5-30B-NVFP4
