#!/bin/bash
# The app and CLI must agree on the nearest reachable release tag or plist fallback for plugin kit downloads.
# Pass the built CLI as the first argument to check its --version report and /props as well.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
plist="$tmp/Info.plist"
/usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string 26.10.3" "$plist" >/dev/null
fail=0
check() { if [ "$2" = "$3" ]; then :; else echo "FAIL $1: got '$2', want '$3'"; fail=1; fi; }
repo="$tmp/repo"; git init -q "$repo"
c() { git -C "$repo" -c user.name=t -c user.email=t@t commit -q --allow-empty -m "$1"; }
c one
check "no tag" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.10.3"
git -C "$repo" tag v26.11.1; c two; git -C "$repo" tag v26.11.2; c three
check "nearest reachable release tag" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.11.2"
git -C "$repo" tag v26.11.3-pre-release.1
check "a pre-release tag is not a release" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.11.2"
git -C "$repo" tag not-a-version
check "other tags are ignored" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.11.2"

# Exercise the production Zig resolver without compiling MLX.
zig=${ZIG:-"$ROOT/.zig-toolchain/zig"}
if [[ -z "${ZIG:-}" && ! -x "$zig" ]]; then zig=zig; fi
zig="$(realpath "$(command -v "$zig")")"
mkdir -p "$repo/app"
cp "$ROOT/build/config.zig" "$repo/config.zig"
cp "$plist" "$repo/app/Info.plist"
cat > "$repo/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    const v = @import("config.zig").Version.resolve(b);
    const output = b.addWriteFiles().add("version", b.fmt("{s}\n{s}", .{ v.release, v.display(b) }));
    b.getInstallStep().dependOn(&b.addInstallFile(output, "version").step);
}
ZIG
git -C "$repo" add app/Info.plist build.zig config.zig
c fixture
git -C "$repo" -c protocol.file.allow=always submodule add -q "$repo" dependency
c dependency

fixture_version() (
    cd "$1" || exit 1
    shift
    "$zig" build "$@" && cat zig-out/version
)

sha="$(git -C "$repo" rev-parse --short=12 HEAD)"
clean=$(printf '26.11.2\n26.11.2 (source %s)' "$sha")
dirty=$(printf '26.11.2\n26.11.2 (source %s-dirty)' "$sha")
git -C "$repo" tag v26.12.1rc1
git -C "$repo" tag v26.12.1.0
check "app skips non-release tags at HEAD" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.11.2"
check "CLI at a commit past a release" "$(fixture_version "$repo")" "$clean"

echo '// build-mlx.sh patches tracked dependency sources' >> "$repo/dependency/build.zig"
check "patched dependency sources keep the checkout revision" "$(fixture_version "$repo")" "$clean"
git -C "$repo/dependency" -c user.name=t -c user.email=t@t commit -qam "another pin"
check "changed dependency pin" "$(fixture_version "$repo")" "$dirty"
git -C "$repo" submodule update -q --checkout dependency

echo '// local edit' >> "$repo/build.zig"
check "CLI rebuilt from a dirty tree" "$(fixture_version "$repo")" "$dirty"
# An invalid diff algorithm makes git diff fail while git describe can still identify HEAD.
unknown=$(GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=diff.algorithm GIT_CONFIG_VALUE_0=invalid fixture_version "$repo")
check "a failed diff cannot certify a clean build" "$unknown" "$(printf '26.11.2\n26.11.2 (source %s-unknown)' "$sha")"
check "explicit release stamp" "$(fixture_version "$repo" -Dversion=26.12.1)" $'26.12.1\n26.12.1'

git -C "$repo" tag -d v26.11.2 v26.11.1 >/dev/null
check "no reachable release" "$(fixture_version "$repo")" "$(printf '26.10.3\n26.10.3 (source %s-dirty)' "$sha")"
git -C "$repo" tag v26.12.2
check "release tag at HEAD" "$(fixture_version "$repo")" "$(printf '26.12.2\n26.12.2 (source %s-dirty)' "$sha")"

mkdir "$repo/archive"
git -C "$repo" archive HEAD | tar -x -C "$repo/archive"
check "source archive" "$(fixture_version "$repo/archive")" $'26.10.3\n26.10.3 (source)'
check "archived app inside another checkout" "$(bash "$ROOT/scripts/dev-version.sh" "$repo/archive" "$plist")" "26.10.3"

if [[ $# -gt 0 ]]; then
    binary=$1
    output=$("$binary" --version)
    first_line=${output%%$'\n'*}
    release=$(bash "$ROOT/scripts/dev-version.sh" "$ROOT" "$ROOT/app/Info.plist")
    rev=$(git -C "$ROOT" rev-parse --short=12 HEAD)
    case "$first_line" in
        "mlx-serve $release (source $rev)"*) ;;
        "mlx-serve $release (source $rev-dirty)"*) rev="$rev-dirty" ;;
        *) echo "FAIL built CLI: got '$first_line', expected release $release at $rev"; fail=1 ;;
    esac

    source "$ROOT/tests/lib/server.sh"
    port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    url="http://127.0.0.1:$port"
    mkdir "$tmp/home" "$tmp/models"
    HOME="$tmp/home" "$binary" --serve --host 127.0.0.1 --port "$port" \
        --model-dir "$tmp/models" --log-file off >"$tmp/server.log" 2>&1 &
    pid=$!
    trap 'srv_stop "$pid"; rm -rf "$tmp"' EXIT
    srv_wait_health "$url" 120 0.5 "$pid" || { cat "$tmp/server.log"; exit 1; }
    versions=$(curl -fsS -m 5 "$url/props" |
        python3 -c 'import json, sys
props = json.load(sys.stdin)
settings = props["settings"]
print(props["server_version"], settings["version"], settings.get("revision", ""))') || {
        echo "FAIL could not read version fields from /props" >&2
        cat "$tmp/server.log" >&2
        exit 1
    }
    read -r server_version settings_version revision <<< "$versions"
    check "/props keeps the release number" "$server_version" "$release"
    check "/props settings keep the release number" "$settings_version" "$release"
    check "/props settings match the CLI revision" "$revision" "$rev"
fi
exit $fail
