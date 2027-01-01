#!/usr/bin/env bash
# A CUDA-linked CLI can report its version even with no visible GPU.
set -euo pipefail
[[ $(uname -s) == Linux ]] || { echo "SKIP Linux only"; exit 0; }
binary=${1:-"$(dirname "$0")/../zig-out/bin/mlx-serve"}
# A nonzero cap exercises startup even when the caller disabled cache limits.
report=$(CUDA_VISIBLE_DEVICES="" MLX_SERVE_CACHE_LIMIT=67108864 "$binary" --version)
grep -q '^mlx-serve ' <<<"$report"
grep -q '^mlx ' <<<"$report"
echo "PASS --version with no visible CUDA device"
