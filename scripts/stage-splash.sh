#!/usr/bin/env bash
# Stage Splash's native engine (github.com/incoai/splash, Apache-2.0) into lib/splash/: splash, its Metal
# libraries, LICENSE, THIRD_PARTY_NOTICES and splash.version. app/build.sh and release.yml bundle what is there.
# The pinned release's binaries; its source at the same tag only when those do not serve our protocol.
# SPLASH_SRC=<checkout> builds that checkout instead (development). SPLASH_DMG=<file> is a downloaded release.
# The tag, its commit and the DMG's sha256 are pinned here: bump them together.
set -euo pipefail

SPLASH_TAG="1.9.2"
SPLASH_COMMIT="9b9c018a3c98277a1c245917b24a96858ec18f5a"
SPLASH_SHA256="fb1e07b9dd8b6a947952827363cd856bb5c2875e6dd464e3ee965092cba02e08"
# The first bytes of a frame: "SPLH" and protocol version 21 (src/engines/splash/protocol.zig).
SPLASH_HELLO="53504c481500"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$REPO_ROOT/lib/splash"
PIN="$SPLASH_TAG $SPLASH_SHA256"

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "[stage-splash] Splash runs on Apple silicon macOS only — skipping"
  exit 0
fi
if [ -z "${SPLASH_SRC:-}" ] && [ -x "$DEST/splash" ] && [ "$(cat "$DEST/.pin" 2>/dev/null)" = "$PIN" ]; then
  echo "[stage-splash] lib/splash already at $SPLASH_TAG — nothing to do"
  exit 0
fi

TMP="$(mktemp -d)"
STAGE="$TMP/stage"
mkdir "$STAGE" "$TMP/mnt" "$TMP/empty"
trap 'hdiutil detach "$TMP/mnt" >/dev/null 2>&1 || true; rm -rf "$TMP"' EXIT

# The release's binaries, out of its signed and notarized app.
from_release() {
  local dmg="${SPLASH_DMG:-$TMP/splash.dmg}" got f
  if [ -z "${SPLASH_DMG:-}" ]; then
    local url="https://github.com/incoai/splash/releases/download/$SPLASH_TAG/Splash-$SPLASH_TAG.dmg"
    echo "[stage-splash] downloading $url"
    curl -fSL --retry 3 -o "$dmg" "$url" || exit 1
  fi
  got="$(shasum -a 256 "$dmg" | awk '{print $1}')"
  if [ "$got" != "$SPLASH_SHA256" ]; then
    echo "[stage-splash] sha256 mismatch: got $got, pinned $SPLASH_SHA256" >&2
    exit 1
  fi
  hdiutil attach -readonly -nobrowse -noautoopen -mountpoint "$TMP/mnt" "$dmg" >/dev/null || return 1
  for f in engine/splash engine/splash.metallib engine/host-step.metallib LICENSE THIRD_PARTY_NOTICES; do
    cp "$TMP/mnt/Splash.app/Contents/Resources/splash/$f" "$STAGE/" || return 1
  done
}

from_source() { # <checkout>
  local f
  echo "[stage-splash] building Splash from $1..."
  make -C "$1" -j"$(sysctl -n hw.ncpu)"
  for f in build/splash build/splash.metallib build/host-step.metallib LICENSE THIRD_PARTY_NOTICES; do
    cp "$1/$f" "$STAGE/"
  done
}

# Whether the staged binary speaks our protocol. A Mac that cannot run it takes the pin's word.
speaks_protocol() {
  "$STAGE/splash" device-check >/dev/null 2>&1 || return 0
  local hello
  hello="$("$STAGE/splash" serve-native "$TMP/empty" auto auto </dev/null 2>/dev/null | head -c 6 | xxd -p || true)"
  [ "$hello" = "$SPLASH_HELLO" ]
}

VERSION="$SPLASH_TAG"
if [ -n "${SPLASH_SRC:-}" ]; then
  from_source "$SPLASH_SRC"
  VERSION="$(git -C "$SPLASH_SRC" describe --tags --always --dirty 2>/dev/null || echo local)"
  PIN=""
elif ! { from_release && speaks_protocol; }; then
  echo "[stage-splash] the $SPLASH_TAG release has no usable binary — building the tag"
  git clone -q --depth 1 --branch "$SPLASH_TAG" https://github.com/incoai/splash "$TMP/src"
  if [ "$(git -C "$TMP/src" rev-parse HEAD)" != "$SPLASH_COMMIT" ]; then
    echo "[stage-splash] tag $SPLASH_TAG no longer names $SPLASH_COMMIT" >&2
    exit 1
  fi
  from_source "$TMP/src"
fi
if ! speaks_protocol; then
  echo "[stage-splash] this Splash does not speak the protocol mlx-serve does" >&2
  exit 1
fi

rm -rf "$DEST"
mkdir -p "$DEST"
cp "$STAGE"/* "$DEST/"
chmod +x "$DEST/splash"
echo "$VERSION" > "$DEST/splash.version"
if [ -n "$PIN" ]; then echo "$PIN" > "$DEST/.pin"; fi
echo "[stage-splash] staged Splash $VERSION in $DEST"
