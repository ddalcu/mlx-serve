#!/usr/bin/env bash
# Every server unit must be type-checked without requesting an object, even on a cold cache.
set -euo pipefail
cd "$(dirname "$0")/.."
log=$("${ZIG:-.zig-toolchain/zig}" build check -Dunits=true --verbose 2>&1) || { echo "$log" >&2; exit 1; }
awk '
    / zig build-obj |\/zig build-obj / {
        if (!/ -fno-emit-bin /) { print "check emitted an object: " $0; failed=1 }
        host += / --name host /
        engine += / --name engine-mlx /
        modules += / --name engine-modules /
        plugins += / --name unit-[0-9]+ /
    }
    END { exit failed || !host || !engine || !modules || !plugins }
' <<< "$log"
