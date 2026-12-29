#!/bin/bash
# Use the nearest reachable release tag (vYY.M.N) so the app fetches the matching plugin kit.
# Without a release tag, fall back to the version in the supplied plist.
# Usage: dev-version.sh <repo> <Info.plist>
set -euo pipefail
tag=
# An archive unpacked inside another checkout must not inherit its parent's tags.
if [[ -e "$1/.git" ]]; then
    tag="$(git -C "$1" describe --tags --abbrev=0 --match 'v[0-9]*.[0-9]*.[0-9]*' \
        --exclude 'v*[!0-9.]*' --exclude '*.*.*.*' 2>/dev/null || true)"
fi
if [[ "$tag" =~ ^v([0-9]+\.[0-9]+\.[0-9]+)$ ]]; then
    echo "${BASH_REMATCH[1]}"
else
    /usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$2"
fi
