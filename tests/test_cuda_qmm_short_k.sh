#!/usr/bin/env bash
# CUDA quantized matmuls over a K of one or two tiles read nothing past their operands (memcheck) and
# match the dequantized product. Usage: tests/test_cuda_qmm_short_k.sh [lib/mlx]
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-lib/mlx}
cuda=${CUDA_HOME:-/usr/local/cuda}
sanitizer=$(command -v compute-sanitizer || echo "$cuda/bin/compute-sanitizer")
[[ -x "$sanitizer" ]] || { echo 'SKIP (requires compute-sanitizer)'; exit 0; }
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
cat >"$work/qmm.cpp" <<'CPP'
#include "mlx/mlx.h"
#include <cstdio>
#include <random>
using namespace mlx::core;

int main() {
  if (!gpu::is_available()) return 77;
  std::mt19937 rng(17);
  auto matrix = [&](int m, int k) {
    std::vector<float> data(m * k);
    for (float& x : data) x = int(rng() % 1025) / 512.f - 1.f;
    return array(data.begin(), {m, k}, bfloat16);
  };
  // N x K packed weights fill their allocation exactly: a read past the last row leaves it.
  for (int bits : {4, 8}) {
    for (int k : {64, 128, 192}) {
      auto q = quantize(matrix(128, k), 64, bits);
      auto w = astype(dequantize(q[0], q[1], q[2], 64, bits), float32);
      for (int m : {8, 64, 700, 2048}) {
        auto x = matrix(m, k);
        auto y = quantized_matmul(x, q[0], q[1], q[2], true, 64, bits);
        auto want = matmul(astype(x, float32), transpose(w));
        if (!allclose(astype(y, float32), want, 2e-2, 2e-1).item<bool>()) {
          std::printf("bits %d K %d M %d: wrong product\n", bits, k, m);
          return 1;
        }
      }
    }
  }
}
CPP
"${CXX:-c++}" -std=c++20 -I"$stage/include" "$work/qmm.cpp" -L"$stage/lib" -lmlx -o "$work/qmm"
export LD_LIBRARY_PATH="$stage/lib:$cuda/lib64:${LD_LIBRARY_PATH:-}"
export MLX_PTX_CACHE_DIR="$work/ptx"
"$work/qmm" || { rc=$?; [[ $rc == 77 ]] && { echo 'SKIP (requires CUDA)'; exit 0; }; exit "$rc"; }
# Padding keeps a neighbouring allocation from hiding the read; MLX's stream-ordered pool is not under test.
"$sanitizer" --tool memcheck --padding 256 --track-stream-ordered-races no --error-exitcode 3 \
    --log-file "$work/memcheck" "$work/qmm" || true
if ! grep -q 'ERROR SUMMARY: 0 errors' "$work/memcheck"; then
    grep -E 'Invalid|     at |Access|nearest allocation|ERROR SUMMARY' "$work/memcheck" | sort | uniq -c | sort -rn | head -12 >&2
    echo 'FAIL: a CUDA quantized matmul reads outside its operands' >&2
    exit 1
fi
echo 'PASS: short-K CUDA quantized matmuls stay inside their operands'
