#!/usr/bin/env bash
# Stage the Linux mlx + mlx-c pair into lib/mlx/ for the Linux serve build
# (build.zig addLinuxServe). The macOS counterpart is scripts/build-mlx.sh.
#
# MLX_BACKEND=cuda (default) builds upstream MLX (the pinned lib/mlx-src) with
# its CUDA backend for NVIDIA GPUs; needs the CUDA toolkit (/opt/cuda or nvcc
# on PATH), cuDNN and BLAS/LAPACK with the LAPACKE header (Arch: cmake cudnn
# openblas cblas lapacke). MLX_CUDA_ARCHITECTURES (e.g. "120", or "75;86;120"
# for RTX 20-50) picks the GPU generations; unset, MLX builds for the local GPU.
# scripts/build-linux.sh runs this with everything else a fresh checkout needs.
#
# MLX_BACKEND=cpu builds the same pinned MLX with its CPU backend only, for
# machines with neither Metal nor CUDA (BLAS/LAPACK prereqs as above).
#
# MLX_BACKEND=omarchy builds the Linux fork tree for Apple Silicon under Linux
# (mlx-omarchy: upstream MLX + the Honeykrisp Vulkan backend overlay + patches),
# prepared ONCE with `cd <mlx-omarchy checkout> && scripts/prepare-mlx.sh`.
#
# mlx-c is the pinned submodule lib/mlxc-src, built against the
# installed MLX headers with MLX_C_USE_SYSTEM_MLX=ON — exactly the binding
# target the macOS build stages from the same submodule.
#
# Usage:
#   ./scripts/build-mlx-linux.sh
#   MLX_BACKEND=cpu ./scripts/build-mlx-linux.sh
#   MLX_BACKEND=omarchy MLX_SOURCE=<staged tree> ./scripts/build-mlx-linux.sh
#   MLX_BACKEND=omarchy MLX_SOURCE=<staged tree> MLX_BUILD_DIR=<existing cmake build> ./scripts/build-mlx-linux.sh
#
# MLX_BUILD_DIR (optional) points at a cmake build dir of MLX_SOURCE (e.g. the
# wheel build's mlx.core dir); its `mlx` target is brought up to date and installed
# from it (an incremental build, not a full one). MLX_COMMIT / MLX_VERSION (optional) are
# stamped into lib/mlx/.version for `mlx-serve --version`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/.work-mlx-linux"
STAGE="$ROOT/lib/mlx"

MLX_BACKEND="${MLX_BACKEND:-cuda}"
MLX_COMMIT="${MLX_COMMIT:-unknown}"
case "$MLX_BACKEND" in
  omarchy)
    MLX_SOURCE="${MLX_SOURCE:?set MLX_SOURCE to the staged Linux mlx tree (mlx-omarchy scripts/prepare-mlx.sh)}"
    BACKEND_FLAGS=(-DMLX_BUILD_CUDA=OFF -DMLX_BUILD_OMARCHY=ON) ;;
  cuda|cpu)
    MLX_SOURCE="${MLX_SOURCE:-$ROOT/lib/mlx-src}"
    WORK="$ROOT/.work-mlx-linux-$MLX_BACKEND"
    [[ "$MLX_COMMIT" == unknown ]] && MLX_COMMIT="$(git -C "$MLX_SOURCE" rev-parse --short=12 HEAD)"
    BACKEND_FLAGS=(-DMLX_BUILD_CUDA=OFF)
    if [[ "$MLX_BACKEND" == cuda ]]; then
      [[ -d /opt/cuda/bin ]] && PATH="/opt/cuda/bin:$PATH"
      command -v nvcc >/dev/null || { echo "error: nvcc not on PATH (install the CUDA toolkit)" >&2; exit 1; }
      BACKEND_FLAGS=(-DMLX_BUILD_CUDA=ON)
      [[ -n "${MLX_CUDA_ARCHITECTURES:-}" ]] && BACKEND_FLAGS+=(-DMLX_CUDA_ARCHITECTURES="$MLX_CUDA_ARCHITECTURES")
    fi ;;
  *) echo "error: MLX_BACKEND must be omarchy, cuda or cpu" >&2; exit 1 ;;
esac
MLX_VERSION="${MLX_VERSION:-unknown}"

[[ -f "$MLX_SOURCE/CMakeLists.txt" ]] || { echo "error: $MLX_SOURCE is not an mlx source tree" >&2; exit 1; }
MLXC_SRC="$ROOT/lib/mlxc-src"
[[ -d "$MLXC_SRC/mlx/c" ]] || {
  echo "error: lib/mlxc-src is missing. Run: git submodule update --init lib/mlxc-src" >&2
  exit 1
}

ZIG="${ZIG:-zig}"
command -v "$ZIG" >/dev/null || { echo "error: zig not on PATH (set ZIG=...)" >&2; exit 1; }
command -v cmake >/dev/null || { echo "error: cmake not on PATH" >&2; exit 1; }
# MLX's CPU backend needs lapacke.h; without it cmake fails late with
# "LAPACK_INCLUDE_DIRS NOTFOUND". MLX never searches openblas/ (Arch), so pass the dir.
LAPACKE_DIR=""
for d in /usr/include /usr/local/include /usr/include/openblas; do
  [[ -f "$d/lapacke.h" ]] && { LAPACKE_DIR="$d"; break; }
done
[[ -n "$LAPACKE_DIR" ]] || {
  echo "error: lapacke.h not found (install LAPACKE: Arch lapacke, Debian/Ubuntu liblapacke-dev)" >&2
  exit 1
}
mkdir -p "$WORK"

# Idempotent: the stage stamp names every input (pins, backend, GPU targets, the
# patches and this script), so a matching stage (a CI cache hit) skips the build.
WANT="mlx=$MLX_COMMIT mlxc=$(git -C "$MLXC_SRC" rev-parse HEAD) target=$MLX_VERSION backend=$MLX_BACKEND cuda_arch=${MLX_CUDA_ARCHITECTURES:-native} inputs=$(cat "$ROOT"/patches/mlx*.patch "${BASH_SOURCE[0]}" | sha256sum | cut -c1-12)"
if [[ "$MLX_COMMIT" != unknown && -f "$STAGE/lib/libmlx.so" && -f "$STAGE/lib/libmlxc.so" && "$(cat "$STAGE/.version" 2>/dev/null)" == "$WANT" ]]; then
  echo "== lib/mlx already staged ($WANT) — nothing to do"
  exit 0
fi

if [[ "$MLX_BACKEND" == cuda ]]; then
  echo "== patch mlx: CUDA fused attention at head dims 256 and 512"
  if grep -q 'load_lane_row' "$MLX_SOURCE/mlx/backend/cuda/scaled_dot_product_attention.cu"; then
    echo "   sdpa: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-cuda-sdpa-head-dim-256-512.patch"
  fi
  echo "== patch mlx: CUDA quantized matmul reads the weights once for all rows and batches"
  if grep -q 'fold the batches into rows' "$MLX_SOURCE/mlx/backend/cuda/quantized/quantized.cpp"; then
    echo "   qmm: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-cuda-qmm-read-weights-once.patch"
  fi
  echo "== patch mlx: CUDA mat-vec rows kernel (GB10 default, MLX_CUDA_QMV_MAX_ROWS)"
  if grep -q 'qmv_rows_kernel' "$MLX_SOURCE/mlx/backend/cuda/quantized/qmm/qmv.cu"; then
    echo "   qmv rows: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-cuda-qmv-rows.patch"
  fi
  echo "== patch mlx: CUDA decode mat-vecs read 16 bytes per load, top-k gathers take them"
  if [[ -f "$MLX_SOURCE/mlx/backend/cuda/gemms/row_dot.cuh" ]]; then
    echo "   decode mat-vec: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-cuda-row-dot-matvec.patch"
  fi
  echo "== patch mlx: CUDA sorted expert gather schedules CTAs per expert"
  if grep -q 'qmm_sm80_expert_kernel' "$MLX_SOURCE/mlx/backend/cuda/device/qmm_sm80.cuh"; then
    echo "   per-expert gather: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-cuda-sorted-gather-experts.patch"
  fi
  echo "== patch mlx: CUDA graphs switch at runtime (mlx_cuda_set_graphs)"
  if grep -q 'mlx_cuda_set_graphs' "$MLX_SOURCE/mlx/backend/cuda/device.cpp"; then
    echo "   graphs switch: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-cuda-graphs-switch.patch"
  fi
  echo "== patch mlx: CUDA sorted expert mat-vec loads each expert once per run of rows"
  if grep -q 'row_dot_sorted_kernel' "$MLX_SOURCE/mlx/backend/cuda/gemms/row_dot.cuh"; then
    echo "   sorted mat-vec: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-cuda-sorted-gather-matvec.patch"
  fi
  echo "== patch mlx: CUDA custom kernels go to the disk kernel cache too"
  if grep -q 'hashes the generated source' "$MLX_SOURCE/mlx/backend/cuda/custom_kernel.cpp"; then
    echo "   custom-kernel disk cache: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-cuda-custom-kernel-disk-cache.patch"
  fi
  echo "== patch mlx: CUDA quantized matmul prefetch stays inside a short K"
  if grep -q 'never multiplied' "$MLX_SOURCE/mlx/backend/cuda/device/qmm_sm80.cuh"; then
    echo "   short-K prefetch: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-cuda-qmm-short-k-prefetch.patch"
  fi
  # A checkout holding an older revision of the row-stride patch must stop the build.
  apply_exact() {
    if git -C "$MLX_SOURCE" apply -p1 --reverse --check "$ROOT/patches/$1" 2>/dev/null; then
      echo "   $1: already applied"
    elif git -C "$MLX_SOURCE" apply -p1 --check "$ROOT/patches/$1" 2>/dev/null; then
      git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/$1"
    else
      echo "ERROR: $MLX_SOURCE holds another revision of $1; reset it to the pinned commit" >&2
      exit 1
    fi
  }
  echo "== patch mlx: CUDA matmul takes a row-padded operand's stride as cuBLAS's leading dimension"
  apply_exact mlx-cuda-matmul-row-stride.patch
fi

# The omarchy tree carries this merged already; only the pinned upstream source needs it.
if [[ "$MLX_BACKEND" != omarchy ]]; then
  echo "== patch mlx: parallel pread batches engage at 2 MiB"
  if grep -q 'batch_size_ = 1 << 21' "$MLX_SOURCE/mlx/io/load.h"; then
    echo "   read batches: already applied"
  else
    git -C "$MLX_SOURCE" apply -p1 "$ROOT/patches/mlx-io-read-batches.patch"
  fi
fi

# ── 1. Build + install libmlx (shared, omarchy Vulkan backend) ──────────
if [[ -n "${MLX_BUILD_DIR:-}" ]]; then
  echo "== install mlx from existing build: $MLX_BUILD_DIR"
  # The sources may have just been patched: bring the target up to date first, so the stamp names what is installed.
  cmake --build "$MLX_BUILD_DIR" --target mlx --parallel "$(nproc)"
  cmake --install "$MLX_BUILD_DIR" --prefix "$WORK/mlx-prefix" >/dev/null
else
  echo "== configure mlx ($MLX_BACKEND): $MLX_SOURCE"
  # GGUF off: llama.cpp/ds4 serve it, and MLX's gguflib exports gguf_get_key & co.,
  # which ELF's flat namespace would bind llama.cpp's own calls to.
  cmake -S "$MLX_SOURCE" -B "$WORK/mlx-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DMLX_BUILD_METAL=OFF \
    -DMLX_BUILD_CPU=ON \
    "${BACKEND_FLAGS[@]}" \
    -DMLX_BUILD_PYTHON_BINDINGS=OFF \
    -DMLX_BUILD_GGUF=OFF \
    -DLAPACK_INCLUDE_DIRS="$LAPACKE_DIR" \
    -DMLX_BUILD_TESTS=OFF \
    -DMLX_BUILD_BENCHMARKS=OFF \
    -DMLX_BUILD_EXAMPLES=OFF
  cmake --build "$WORK/mlx-build" --parallel "$(nproc)"
  cmake --install "$WORK/mlx-build" --prefix "$WORK/mlx-prefix" >/dev/null
fi

# ── 2. Build mlx-c against the fork's installed MLX ─────────────────────
echo "== patch mlx-c for the fork's C++ signatures"
# The files a patch touches are reset first, so an edited patch replaces the old one in a tree that built before.
# The window_size shim only fits a mlx whose fast.h has the parameter; an older fork's sdpa takes the mask directly.
if grep -q 'int window_size' "$WORK/mlx-prefix/include/mlx/fast.h"; then
  SDPA_PATCH=mlxc-sdpa-window-size
else
  echo "   mlx fast.h has no window_size — skipping the sdpa shim"
  SDPA_PATCH=
fi
# mlxc-format-include: v0.8.0's io.h calls std::format without including <format>
# (Apple clang pulls it in transitively; gcc/MSVC fail). Drops when ml-explore/mlx-c#146 lands in a bump.
for patch in $SDPA_PATCH mlxc-format-include mlxc-x86-f16-data-alias; do
  git -C "$MLXC_SRC" checkout -- $(git -C "$MLXC_SRC" apply --numstat -p1 "$ROOT/patches/$patch.patch" | cut -f3)
  git -C "$MLXC_SRC" apply -p1 "$ROOT/patches/$patch.patch"
done

echo "== configure mlx-c: $MLXC_SRC"
# $ORIGIN so libmlxc.so finds the staged libmlx.so sitting next to it; a
# build-tree RUNPATH would point back into $WORK and break after staging.
# The fork's exported `mlx` target carries an INTERFACE link on Vulkan::Headers
# (the omarchy backend), so the consumer project must find_package(Vulkan)
# BEFORE find_package(MLX) — injected right after mlx-c's project() via
# CMAKE_PROJECT_INCLUDE (TOP_LEVEL_INCLUDES runs before project(), where the
# system search paths don't exist yet and find_package fails silently).
if [[ "$MLX_BACKEND" == omarchy ]]; then
  echo 'find_package(Vulkan)' > "$WORK/vulkan-preload.cmake"
else
  : > "$WORK/vulkan-preload.cmake"
fi
cmake -S "$MLXC_SRC" -B "$WORK/mlxc-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DMLX_C_USE_SYSTEM_MLX=ON \
  -DMLX_C_BUILD_EXAMPLES=OFF \
  -DCMAKE_PREFIX_PATH="$WORK/mlx-prefix" \
  -DCMAKE_PROJECT_INCLUDE="$WORK/vulkan-preload.cmake" \
  -DCMAKE_INSTALL_RPATH="\$ORIGIN" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
cmake --build "$WORK/mlxc-build" --target mlxc --parallel "$(nproc)"
cmake --install "$WORK/mlxc-build" --prefix "$WORK/mlx-prefix" >/dev/null

# ── 3. Stage into lib/mlx (the layout addMlxLib expects) ────────────────
echo "== stage $STAGE"
rm -rf "$STAGE"
mkdir -p "$STAGE/include" "$STAGE/lib"
cp -a "$WORK/mlx-prefix/include/." "$STAGE/include/"
find "$WORK/mlx-prefix/lib" -maxdepth 1 -name 'libmlx.so*' -exec cp -a {} "$STAGE/lib/" \;
find "$WORK/mlx-prefix/lib" -maxdepth 1 -name 'libmlxc.so*' -exec cp -a {} "$STAGE/lib/" \;
echo "$WANT" > "$STAGE/.version"

echo "== done: $STAGE"
ls -l "$STAGE/lib" "$STAGE/.version"
