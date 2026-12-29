#!/usr/bin/env bash
# Realita alternates portrait grids above and below the NAX padding crossover.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname) == Darwin ]] || { echo 'SKIP (requires Metal)'; exit 0; }
stage=$PWD/lib/mlx
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
cat >"$work/pad.cpp" <<'CPP'
#include "mlx/mlx.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/config.h"
#include <cstdio>
#include <random>
using namespace mlx::core;

int main() {
  if (!metal::is_nax_available()) return 77;
  std::mt19937 rng(17);
  for (int dim : {72, 80}) {
    for (int n : {280, 784, 280}) {
      std::vector<float> data(n * dim);
      for (float& x : data) x = int(rng() % 1025) / 512.f - 1.f;
      array x(data.begin(), {1, 1, n, dim}, bfloat16);
      auto attend = [&] {
        auto y = fast::scaled_dot_product_attention(x, x, x, 1.f / std::sqrt(float(dim)));
        y.eval();
        return y;
      };
      auto actual = attend();
      auto scope = config::scoped_update({{"MLX_SDPA_PAD_HEAD_DIM", n >= 512}});
      if (!array_equal(actual, attend()).item<bool>()) {
        std::fprintf(stderr, "FAIL: head width %d, %d rows used the previous grid's padding\n", dim, n);
        return 1;
      }
    }
  }
}
CPP
"${CXX:-c++}" -std=c++20 -I"$stage/include" "$work/pad.cpp" -L"$stage/lib" -Wl,-rpath,"$stage/lib" -lmlx -o "$work/pad"
unset MLX_SDPA_PAD_HEAD_DIM
"$work/pad" || { rc=$?; [[ $rc == 77 ]] && { echo 'SKIP (requires NAX)'; exit 0; }; exit "$rc"; }
echo 'PASS: SDPA chooses padding independently for each grid'
