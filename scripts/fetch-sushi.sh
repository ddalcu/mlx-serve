#!/usr/bin/env bash
# Stage Sushi's prebuilt engine dylib (github.com/beamivalice/sushi releases) into lib/sushi: libsushi_engine.dylib
# (mlx-serve's engine table, `mlx_serve_engine_v1`; serves STQ packs) beside its sushi.metallib (it decodes WebP itself).
# The server dlopens it at run time (src/host/engines/sushi.zig); app/build.sh bundles + signs it.
# The tag and the tarball's sha256 are pinned here: bump both together.
set -euo pipefail

SUSHI_TAG="v1.11.1"
SUSHI_SHA256="59a9bc77510776c94e036b398db512e4e28d43cb658728d301c2bfe11578f285"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$REPO_ROOT/lib/sushi"
STAMP="$DEST/.version"
FILES=(libsushi_engine.dylib sushi.metallib)

if [ "$(uname -s)" != Darwin ]; then echo "[fetch-sushi] macOS only — skipping"; exit 0; fi
if [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$SUSHI_TAG" ] && [ -f "$DEST/libsushi_engine.dylib" ]; then
  echo "[fetch-sushi] lib/sushi already at $SUSHI_TAG — nothing to do"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
URL="https://github.com/beamivalice/sushi/releases/download/$SUSHI_TAG/sushi-bin-macos-arm64.tar.gz"
echo "[fetch-sushi] downloading $URL"
curl -fSL --retry 3 -o "$TMP/sushi.tgz" "$URL"
GOT="$(shasum -a 256 "$TMP/sushi.tgz" | awk '{print $1}')"
if [ "$GOT" != "$SUSHI_SHA256" ]; then
  echo "[fetch-sushi] sha256 mismatch: got $GOT, pinned $SUSHI_SHA256" >&2
  exit 1
fi
tar -xzf "$TMP/sushi.tgz" -C "$TMP" "${FILES[@]/#/sushi-macos-arm64/lib/}"
rm -rf "$DEST"
mkdir -p "$DEST"
for f in "${FILES[@]}"; do cp "$TMP/sushi-macos-arm64/lib/$f" "$DEST/"; done
echo "$SUSHI_TAG" > "$STAMP"
echo "[fetch-sushi] staged Sushi $SUSHI_TAG in $DEST"
