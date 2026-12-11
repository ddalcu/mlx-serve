#!/usr/bin/env bash
# One-shot Linux (NVIDIA CUDA) build from a fresh checkout: checks prerequisites,
# initializes the submodules, stages Zig, MLX + mlx-c, ds4 and llama.cpp, then
# builds zig-out/bin/mlx-serve.
#
#   ./scripts/build-linux.sh
#
# CUDA_ARCH  GPU compute capabilities to build for, e.g. "120" or "75;86;120"
#            (one build for RTX 20-50). Default: the local GPUs' (nvidia-smi).
# ZIG_CPU    CPU baseline for the zig build, e.g. x86_64_v3 (CI); default native.
#            ds4 reads NATIVE_CPU_FLAG the same way (default -march=native).
# ZIG_OPTIMIZE    `zig build -Doptimize=`, default ReleaseFast (CI: Debug on a PR, never for a binary anyone runs).
# ZIG_BUILD_ARGS  Extra `zig build` arguments, space separated (CI: -Dunits=true -Dunit-groups=4 -Dstrip=true on a PR).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ -d /opt/cuda/bin ]] && PATH="/opt/cuda/bin:$PATH"

# ── Base prerequisites (always needed, even on warm stage hits) ─────────────
missing=()
need_cmd() { command -v "$1" >/dev/null || missing+=("$2"); }
need_file() { # description, candidate paths...
  local what="$1"; shift
  for f in "$@"; do [[ -e "$f" ]] && return; done
  missing+=("$what")
}
need_cmd git  "git"
need_cmd curl "curl"
need_file "libwebp (Arch: libwebp, Ubuntu: libwebp-dev)" /usr/include/webp/decode.h /usr/lib/x86_64-linux-gnu/libwebp.so /usr/lib/aarch64-linux-gnu/libwebp.so /usr/lib/libwebp.so
need_file "Avahi dns_sd compat (Arch: avahi, Ubuntu: libavahi-compat-libdnssd-dev)" /usr/include/dns_sd.h /usr/include/avahi-compat-libdns_sd/dns_sd.h
if ((${#missing[@]})); then
  echo "error: missing build prerequisites:" >&2
  printf '  - %s\n' "${missing[@]}" >&2
  exit 1
fi

if [[ -z "${CUDA_ARCH:-}" ]]; then
  command -v nvidia-smi >/dev/null && CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d . | sort -u | paste -sd';')"
  [[ -n "${CUDA_ARCH:-}" ]] || { echo "error: no NVIDIA GPU detected; set CUDA_ARCH (e.g. CUDA_ARCH=\"75;86;120\")" >&2; exit 1; }
fi
echo "== CUDA_ARCH=$CUDA_ARCH"

# ── Sources and toolchain ───────────────────────────────────────────────────
bash scripts/check-submodules.sh --fix
bash scripts/fetch-zig.sh
ZIG="$ROOT/.zig-toolchain/zig"

# build-mlx-linux.sh's own stage check: anything it would not accept, an input override included, runs it.
mlx_staged() {
  [[ -z "${MLX_SOURCE:-}${MLX_COMMIT:-}${MLX_VERSION:-}" ]] || return 1
  local commit mlxc inputs
  commit="$(git -C lib/mlx-src rev-parse --short=12 HEAD)" || return 1
  mlxc="$(git -C lib/mlxc-src rev-parse HEAD)" || return 1
  inputs="$(cat patches/mlx*.patch scripts/build-mlx-linux.sh | sha256sum | cut -c1-12)"
  [[ -f lib/mlx/lib/libmlx.so && -f lib/mlx/lib/libmlxc.so &&
    "$(cat lib/mlx/.version 2>/dev/null)" == "mlx=$commit mlxc=$mlxc target=unknown backend=cuda cuda_arch=$CUDA_ARCH inputs=$inputs" ]]
}

ds4_staged() {
  local flavor
  flavor="$(git -C "$ROOT/lib/ds4" rev-parse HEAD) $CUDA_ARCH ${NATIVE_CPU_FLAG:-native} $(sha256sum "$ROOT/scripts/build-ds4-linux.sh" | cut -c1-12)"
  [[ -f "$ROOT/lib/ds4-linux/libds4.so" && "$(cat "$ROOT/lib/ds4-linux/.flavor" 2>/dev/null)" == "$flavor" ]]
}

# ── Stage-stamp checks before CUDA/build tool prerequisites ─────────────────
mlx_warm=false
ds4_warm=false
mlx_staged && mlx_warm=true
ds4_staged && ds4_warm=true

if [[ "$mlx_warm" != true || "$ds4_warm" != true ]]; then
  need_cmd nvcc "CUDA toolkit 13 (nvcc; Arch: cuda, Ubuntu: cuda-toolkit-13 from NVIDIA's repo)"
fi
if [[ "$mlx_warm" != true ]]; then
  need_cmd cmake "cmake"
  need_file "cuDNN (Arch: cudnn, Ubuntu: cudnn9-cuda-13)" /usr/include/cudnn.h /usr/include/x86_64-linux-gnu/cudnn.h /usr/include/aarch64-linux-gnu/cudnn.h /opt/cuda/include/cudnn.h /usr/local/cuda/include/cudnn.h
  need_file "LAPACKE + OpenBLAS (Arch: lapacke openblas cblas, Ubuntu: liblapacke-dev libopenblas-dev)" /usr/include/lapacke.h /usr/local/include/lapacke.h /usr/include/openblas/lapacke.h
fi
if [[ "$ds4_warm" != true ]]; then
  need_cmd make "make"
  need_cmd g++  "g++ (GCC)"
fi
if ((${#missing[@]})); then
  echo "error: missing build prerequisites:" >&2
  printf '  - %s\n' "${missing[@]}" >&2
  exit 1
fi

# ── Engines: MLX + mlx-c, ds4, llama.cpp ────────────────────────────────────
if [[ "$mlx_warm" != true ]]; then
  MLX_BACKEND=cuda MLX_CUDA_ARCHITECTURES="$CUDA_ARCH" ZIG="$ZIG" bash scripts/build-mlx-linux.sh
else
  echo "== lib/mlx already staged — nothing to do"
fi
if [[ "$ds4_warm" != true ]]; then
  CUDA_ARCH="$CUDA_ARCH" bash scripts/build-ds4-linux.sh
else
  echo "== lib/ds4-linux/libds4.so already staged — nothing to do"
fi
bash scripts/fetch-llama.sh

# ── mlx-serve ───────────────────────────────────────────────────────────────
# shellcheck disable=SC2086
"$ZIG" build -Doptimize="${ZIG_OPTIMIZE:-ReleaseFast}" --summary all ${ZIG_CPU:+-Dcpu=$ZIG_CPU} -Dds4-commit="$(git -C lib/ds4 rev-parse --short HEAD)" ${ZIG_BUILD_ARGS:-}
echo "== built $ROOT/zig-out/bin/mlx-serve"
