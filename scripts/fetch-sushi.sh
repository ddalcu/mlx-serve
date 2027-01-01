#!/usr/bin/env bash
# Build Sushi's engine and matching metallib from the pinned release until it trims parked KV upstream.
set -euo pipefail

SUSHI_REV="c9c2d70d017bed12145aab6bd9079f2dc48de95e" # v2.0.0
SUSHI_SHA256="b89ce2ee7a17ebdcb1d4729c8d8feb20d9e64d53c2da96a8b2fef06642815f68"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$REPO_ROOT/lib/sushi"
STAMP="$DEST/.version"
PATCH="$REPO_ROOT/patches/sushi-trim-parked-kv.patch"

if [ "$(uname -s)" != Darwin ]; then echo "[fetch-sushi] macOS only — skipping"; exit 0; fi
BUILD="$SUSHI_REV-$(shasum -a 256 "$PATCH" | awk '{print $1}')"
if [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$BUILD" ] && [ -f "$DEST/libsushi_engine.dylib" ] && [ -f "$DEST/sushi.metallib" ]; then
  echo "[fetch-sushi] lib/sushi is current"
  exit 0
fi

bash "$REPO_ROOT/scripts/fetch-zig.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
URL="https://codeload.github.com/beamivalice/sushi/tar.gz/$SUSHI_REV"
echo "[fetch-sushi] downloading $URL"
curl -fSL --retry 3 -o "$TMP/sushi.tgz" "$URL"
GOT="$(shasum -a 256 "$TMP/sushi.tgz" | awk '{print $1}')"
if [ "$GOT" != "$SUSHI_SHA256" ]; then
  echo "[fetch-sushi] sha256 mismatch: got $GOT, pinned $SUSHI_SHA256" >&2
  exit 1
fi
tar -xzf "$TMP/sushi.tgz" -C "$TMP"
(
  cd "$TMP/sushi-$SUSHI_REV"
  patch -p1 < "$PATCH"
  "$REPO_ROOT/.zig-toolchain/zig" build engine-dylib -Doptimize=ReleaseFast \
    -Darchs=qwen4,dsv41,mistral5,hy4flash -Dgit-sha="$SUSHI_REV" -p "$TMP/out"
)
mkdir -p "$DEST"
for f in libsushi_engine.dylib sushi.metallib; do mv "$TMP/out/lib/$f" "$DEST/$f"; done
echo "$BUILD" > "$STAMP"
echo "[fetch-sushi] staged Sushi in $DEST"
