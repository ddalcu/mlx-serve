#!/usr/bin/env bash
# Without arguments, test the Linux loader with libc alone. With a server, inspect its exports without running it.
set -euo pipefail
[[ $(uname -s) == Linux ]] || { echo "SKIP: Linux only"; exit 0; }
cd "$(dirname "$0")/.."
if [[ $# == 0 ]]; then
    umask 002
    # With a shared cache, --build-file can reuse the server's build graph.
    "${ZIG:-$PWD/.zig-toolchain/zig}" build --build-file build-plugin-tests.zig \
        --cache-dir .zig-cache/plugin-trust -Doptimize=ReleaseFast
    binary=zig-out/bin/plugin-trust
    timeout 30 "$binary"
else
    binary=$1
fi
exports=$(nm -D --defined-only "$binary" | awk '{print $3}')
grep -qx mlx_serve_kernels_resolve <<<"$exports"
grep -q '^mlx_serve_shared_outside_plugins_' <<<"$exports"
grep -q '^mlx_serve_shared_tls_' <<<"$exports"
if grep -E '^(_Znwm|_ZdlPv|__cxa_throw|_Unwind_)' <<<"$exports"; then exit 1; fi
