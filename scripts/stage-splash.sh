#!/usr/bin/env bash
# Stage Splash's native engine binary and Metal 4 shader libraries (github.com/incoai/splash, Apache-2.0) into
# lib/splash/: splash (serve-native + device-check), splash.metallib and optional host-step.metallib.
# Runs from a sibling checkout (SPLASH_SRC, default ../splash) and skips cleanly when absent or off macOS.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${SPLASH_SRC:-$REPO_ROOT/../splash}"
DEST="$REPO_ROOT/lib/splash"

if [ "$(uname -s)" != Darwin ]; then
  echo "[stage-splash] macOS only — skipping"
  exit 0
fi
if [ ! -d "$SRC" ]; then
  echo "[stage-splash] $SRC not found — skipping (Splash optional)"
  exit 0
fi

if [ ! -x "$SRC/build/splash" ] || [ ! -f "$SRC/build/splash.metallib" ]; then
  echo "[stage-splash] building Splash native runtime in $SRC..."
  make -C "$SRC" -j"$(sysctl -n hw.ncpu)"
fi

mkdir -p "$DEST"
cp "$SRC/build/splash" "$DEST/splash"
chmod +x "$DEST/splash"
cp "$SRC/build/splash.metallib" "$DEST/splash.metallib"
if [ -f "$SRC/build/host-step.metallib" ]; then
  cp "$SRC/build/host-step.metallib" "$DEST/host-step.metallib"
fi
git -C "$SRC" rev-parse --short HEAD 2>/dev/null > "$DEST/.version" || echo "local" > "$DEST/.version"
echo "[stage-splash] staged Splash ($(cat "$DEST/.version")) in $DEST"
