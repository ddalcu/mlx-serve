#!/bin/bash
# The Swift suite, ~30s on an M4 Max once built.
#
# One process, deliberately not `swift test --parallel`: SwiftPM's parallel
# mode launches a fresh xctest process per TEST, ~3500 of them, and that
# launch cost now outweighs the parallelism (measured 2026-09-18: 30s serial
# vs 49s parallel). It also kept tripping over the classes that share
# `UserDefaults.standard`, which a single process never does.
set -euo pipefail
cd "$(dirname "$0")"

skip_build=false
extra_args=()
for arg in "$@"; do
  if [ "$arg" = "--skip-build" ]; then
    skip_build=true
  else
    extra_args+=("$arg")
  fi
done

if [ "$skip_build" = true ] && [ "${#extra_args[@]}" -eq 0 ] && xcrun --find xctest >/dev/null 2>&1; then
  bundle=""
  for candidate in \
    .build/debug/MLXCoreTests.xctest \
    .build/debug/MLXCorePackageTests.xctest \
    .build/out/Products/Debug/MLXCoreTests.xctest \
    .build/out/Products/Debug/MLXCorePackageTests.xctest \
    .build/*-apple-macosx/debug/MLXCoreTests.xctest \
    .build/*-apple-macosx/debug/MLXCorePackageTests.xctest; do
    if [ -d "$candidate" ]; then
      bundle="$candidate"
      break
    fi
  done
  if [ -n "$bundle" ]; then
    exec xcrun xctest "$bundle"
  fi
fi

exec swift test "$@"
