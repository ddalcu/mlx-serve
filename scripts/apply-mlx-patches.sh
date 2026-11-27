#!/usr/bin/env bash
# apply-mlx-patches.sh [--stamp] [--mlx <dir>] [--mlxc <dir>]: applies the patches that
# scripts/build-mlx-patches.txt lists, in its order, to an MLX and an mlx-c source tree (git checkouts; the defaults
# are the pinned submodules lib/mlx-src and lib/mlxc-src). A list line names its tree by submodule: `lib/mlx-src`
# lines go to --mlx, `lib/mlxc-src` lines to --mlxc.
#
# Every MLX that mlx-serve's code links is built from trees this script patched: scripts/build-mlx.sh for macOS, and
# the iOS app's own MLX build for the static library `zig build ios-lib` makes. That library calls the allocator
# patch's C exports (mlx_core_account_*, patches/mlx-allocator-accounts.patch) and links no MLX itself, so the app's
# link fails on an MLX built without the patches.
#
# The files a patch touches are reset first, so an edited patch replaces the old one; local edits anywhere else in a
# tree are kept. --stamp prints the patches' stamp (the `patch=` of lib/mlx/.version and build/config.zig: SHA-1 of
# the listed patches in order, 12 hex digits) and applies nothing.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MLX_DIR="$REPO_ROOT/lib/mlx-src"
MLXC_DIR="$REPO_ROOT/lib/mlxc-src"
STAMP_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --stamp) STAMP_ONLY=1; shift ;;
    --mlx) MLX_DIR="${2:?--mlx <dir>}"; shift 2 ;;
    --mlxc) MLXC_DIR="${2:?--mlxc <dir>}"; shift 2 ;;
    *) echo "[apply-mlx-patches] ERROR: unknown argument '$1'" >&2; exit 2 ;;
  esac
done

PATCH_DIRS=()
PATCH_FILES=()
while read -r dir patch || [ -n "$dir" ]; do
  case "$dir" in ''|\#*) continue ;; esac
  case "$dir" in
    lib/mlx-src) PATCH_DIRS+=("$MLX_DIR") ;;
    lib/mlxc-src) PATCH_DIRS+=("$MLXC_DIR") ;;
    *) echo "[apply-mlx-patches] ERROR: build-mlx-patches.txt names '$dir', not lib/mlx-src or lib/mlxc-src" >&2; exit 1 ;;
  esac
  PATCH_FILES+=("$REPO_ROOT/$patch")
done < "$SCRIPT_DIR/build-mlx-patches.txt"

if [ "$STAMP_ONLY" = 1 ]; then
  # An empty list hashes nothing: unguarded, bash 3.2 dies on the unset array and a newer one leaves `cat` on stdin.
  cat /dev/null ${PATCH_FILES[@]+"${PATCH_FILES[@]}"} | shasum | cut -c1-12
  exit 0
fi

for i in ${PATCH_FILES[@]+"${!PATCH_FILES[@]}"}; do
  src="${PATCH_DIRS[$i]}" patch="${PATCH_FILES[$i]}"
  git -C "$src" checkout -- $(git -C "$src" apply --numstat -p1 "$patch" | cut -f3)
  git -C "$src" apply -p1 "$patch"
  echo "[apply-mlx-patches] $(basename "$patch") -> $src"
done
