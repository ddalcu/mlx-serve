#!/usr/bin/env bash
# CUDA SwiGLU compiles one module per dtype, whatever the token count. The parity test runs many counts at two dtypes.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v nvidia-smi >/dev/null || { echo 'SKIP (requires CUDA)'; exit 0; }
export PATH="$PWD/.zig-toolchain:$PATH"
MLX_PTX_CACHE_DIR=$(mktemp -d)
export MLX_PTX_CACHE_DIR
trap 'rm -rf "$MLX_PTX_CACHE_DIR"' EXIT
zig build test -Dtest-filter="fused SwiGLU is bit-identical" "$@"
shopt -s nullglob extglob
modules=("$MLX_PTX_CACHE_DIR"/custom_kernel_mlxserve_swiglu_!(joined_*).ptx)
echo "${#modules[@]} SwiGLU modules, expected 2"
[[ ${#modules[@]} == 2 ]]
