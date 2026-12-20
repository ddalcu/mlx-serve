#!/bin/bash
# Unrelated shell IDs must not invalidate test results.
set -eu
cd "$(dirname "$0")/.."
run_suite() {
    SHELL_TOOL_CALL_ID="$1" zig build test -Doptimize=ReleaseFast --summary all -j18 2>&1
}
out=$(run_suite first) || { echo "$out" >&2; exit 1; }
out=$(run_suite second) || { echo "$out" >&2; exit 1; }
for suite in core llm media contracts; do
    runs=$(grep "run test-$suite " <<< "$out") || { echo "missing $suite"; exit 1; }
    if grep -v ' cached$' <<< "$runs"; then echo "expected all $suite runs cached"; exit 1; fi
done
grep -q 'run exe test-inputs (inputs) cached' <<< "$out" || { echo 'expected cached input scan'; exit 1; }
grep -q 'run .*kit_embeds.* cached' <<< "$out" || { echo 'expected cached kit embed check'; exit 1; }
grep -q 'run test build-kit-test cached' <<< "$out" || { echo 'expected cached kit closure test'; exit 1; }

# Kernel overrides can change in place. Both Zig's run cache and the per-test cache must be bypassed.
check_override() {
    out=$(MLX_SERVE_KERNEL_DIR="$1" zig build test-media -Doptimize=ReleaseFast --summary all -j18 2>&1) || { echo "$out" >&2; exit 1; }
    if grep -Eq 'run test-media .*cached|run exe test-inputs|\[test-cache\]' <<< "$out"; then
        echo 'expected fresh tests with an external kernel directory'
        exit 1
    fi
}
check_override "$PWD/src"
