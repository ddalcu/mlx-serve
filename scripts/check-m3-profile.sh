#!/bin/bash
# Verify the generic and M3 Ultra 512 GiB profile builds, binary smoke checks, lint and tests.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:/opt/homebrew/sbin:$PATH"
ZIG=${ZIG:-./.zig-toolchain/zig}
if [ ! -x "$ZIG" ]; then ZIG=zig; fi

echo "== generic build"
"$ZIG" build -Doptimize=ReleaseFast
./zig-out/bin/mlx-serve --version
./zig-out/bin/mlx-serve --help >/dev/null

echo "== M3 Ultra profile build"
"$ZIG" build -Doptimize=ReleaseFast -Dtarget-m3ultra --prefix zig-out-m3
./zig-out-m3/bin/mlx-serve --version
./zig-out-m3/bin/mlx-serve --help >/dev/null

gen=$(stat -f %z zig-out/bin/mlx-serve)
m3=$(stat -f %z zig-out-m3/bin/mlx-serve)
echo "== sizes: generic=${gen} bytes m3-profile=${m3} bytes"
if [ "$m3" -ge "$gen" ]; then
	echo "m3 profile binary is not smaller than the generic binary" >&2
	exit 1
fi

echo "== lint"
"$ZIG" build lint

echo "== targeted unit tests"
for filter in "M3 Ultra 512" "GroupCost"; do
    "$ZIG" build test-core -Dtest-filter="$filter" --summary all
done
for filter in "engram decode setting" "dsv41 dec moe_fp4 m3 grouped" "dsv41 dec idx_score: the registered kernels" "dsv41 wide attention"; do
    "$ZIG" build test-llm -Dtest-filter="$filter" --summary all
done

echo "m3 profile check passed"
