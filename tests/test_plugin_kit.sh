#!/usr/bin/env bash
# The plugin kit's proof (plan 3.10): the kit staged by `zig build kit` builds `_example` (and a `plugin new`
# copy of it) and `_example_engine` as dylibs with no checkout of the server; `mlx-serve plugin check|fixture|install` take them; and the
# built binary, with plugins switched on in a scratch HOME, loads `_example` and serves its tiny model (the
# plugin's own fixture written as a pack) on /v1/models and /v1/chat/completions. With `--no-plugins` discovery
# skips the pack. No model download: the pack is the plugin's. And the kit's probe, built in the server's optimize mode
# ($OPTIMIZE), binds only to host cells the binary exports, and it exports every one; its own test executable reaches
# the server's facilities through the process's Host table; a plugin's copy of a kit file that declares a server cell
# does not build. Scratch under ~/claude-tmp.
#
# Usage: [OPTIMIZE=<mode>] ./tests/test_plugin_kit.sh [port]   (build first: zig build -Doptimize=ReleaseFast)
set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11391}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/zig-out/bin/mlx-serve"
ZIG="$ROOT/.zig-toolchain/zig"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }
[ -x "$ZIG" ] || { echo "FAIL: stage the pinned Zig first (scripts/fetch-zig.sh)"; exit 1; }

PASS=0; FAIL=0
RED='\033[0;31m'; GREEN='\033[0;32m'; NC='\033[0m'
check() {
    if [ "$2" = "1" ]; then PASS=$((PASS + 1)); echo -e "  ${GREEN}PASS${NC} $1"
    else FAIL=$((FAIL + 1)); echo -e "  ${RED}FAIL${NC} $1"; fi
}

mkdir -p "$HOME/claude-tmp"
SCRATCH="$(mktemp -d "$HOME/claude-tmp/plugin-kit.XXXXXX")"
FAKE_HOME="$SCRATCH/home"
mkdir -p "$FAKE_HOME/.mlx-serve"
LOG="$SCRATCH/server.log"
SRV=""
cleanup() {
    srv_stop "$SRV"
    rm -rf "$SCRATCH"
}
trap cleanup EXIT
mlxs() { HOME="$FAKE_HOME" "$BIN" "$@"; }

echo "[1] the kit stages and builds its example from itself"
(cd "$ROOT" && "$ZIG" build kit) >"$SCRATCH/kit.log" 2>&1
KIT="$(ls -d "$ROOT"/zig-out/kit/mlx-serve-plugin-kit-*/ 2>/dev/null | head -1)"
check "zig build kit staged a kit" "$([ -n "$KIT" ] && [ -f "$KIT/build.zig" ] && echo 1 || echo 0)"
check "the kit carries the C header" "$([ -f "$KIT/include/mlx_serve_plugin.h" ] && echo 1 || echo 0)"
cp -R "$KIT" "$SCRATCH/kit"
KIT="$SCRATCH/kit"
(cd "$KIT/examples/_example" && "$ZIG" build --prefix "$SCRATCH/out/_example" --cache-dir "$SCRATCH/zig-cache") >"$SCRATCH/build.log" 2>&1
DYLIB="$SCRATCH/out/_example/lib/lib_example.dylib"
check "_example builds from the kit alone" "$([ -f "$DYLIB" ] && echo 1 || echo 0)"
# Skip otool's first line, the dylib's own path: a home dir like /Users/mlx
# would match "mlx" there. Only the load commands below it count.
LINKS="$(otool -L "$DYLIB" | tail -n +2)"
check "the dylib links no MLX of its own" "$(grep -q mlx <<<"$LINKS" && echo 0 || echo 1)"

echo "[2] plugin new | check | fixture | install"
mlxs plugin new toy --kit "$KIT" --dir "$SCRATCH" >/dev/null 2>&1
(cd "$SCRATCH/toy" && "$ZIG" build --cache-dir "$SCRATCH/zig-cache") >>"$SCRATCH/build.log" 2>&1
check "plugin new toy builds libtoy.dylib" "$([ -f "$SCRATCH/toy/zig-out/lib/libtoy.dylib" ] && echo 1 || echo 0)"
check "plugin check passes the new plugin" "$(mlxs plugin check "$SCRATCH/toy" >/dev/null 2>&1 && echo 1 || echo 0)"
PACK="$SCRATCH/models/t/example"
mlxs plugin fixture "$DYLIB" "$PACK" >/dev/null 2>&1
check "plugin fixture writes a pack" "$([ -f "$PACK/config.json" ] && [ -f "$PACK/tokenizer.json" ] && echo 1 || echo 0)"
mlxs plugin check "$DYLIB" --model "$PACK" >"$SCRATCH/check.log" 2>&1
check "plugin check --model into a file: conformant, claims and parses the pack" "$(grep -q 'passes the conformance suite' "$SCRATCH/check.log" && grep -q 'claims and parses' "$SCRATCH/check.log" && echo 1 || echo 0)"
mlxs plugin install "$DYLIB" >/dev/null 2>&1
RECEIPT="$FAKE_HOME/.mlx-serve/plugins/_example.json"
SHA="$(shasum -a 256 "$FAKE_HOME/.mlx-serve/plugins/_example.dylib" 2>/dev/null | cut -d' ' -f1)"
check "the receipt records the file's hash" "$(grep -q "\"sha256\":\"$SHA\"" "$RECEIPT" 2>/dev/null && echo 1 || echo 0)"
check "the receipt records version and signer" "$(grep -q '"version":"0.1.0"' "$RECEIPT" && grep -q '"signature":"' "$RECEIPT" && echo 1 || echo 0)"
xattr -w com.apple.quarantine "0081;00000000;Safari;" "$SCRATCH/toy/zig-out/lib/libtoy.dylib"
check "a quarantined dylib is not installed unconfirmed" "$(mlxs plugin install "$SCRATCH/toy/zig-out/lib/libtoy.dylib" </dev/null >/dev/null 2>&1 && echo 0 || echo 1)"
check "... and leaves nothing in the plugins folder" "$([ ! -e "$FAKE_HOME/.mlx-serve/plugins/toy.dylib" ] && echo 1 || echo 0)"

URL="http://127.0.0.1:$PORT"
serve() {
    HOME="$FAKE_HOME" "$BIN" --serve --model-dir "$SCRATCH/models" --port "$PORT" --log-level debug --log-file off "$@" >"$LOG" 2>&1 &
    SRV=$!
}
row() { curl -s "$URL/v1/models" | python3 -c "import json,sys; r=[m for m in json.load(sys.stdin)['data'] if m['id']==sys.argv[1]]; print(json.dumps(r[0]) if r else '')" "$1"; }
field() { python3 -c "import json,sys; d=json.loads(sys.argv[1] or 'null'); print((d or {}).get(sys.argv[2], ''))" "$1" "$2"; }

echo "[3] the built binary loads _example and serves its pack"
echo '{"enabled": true}' >"$FAKE_HOME/.mlx-serve/plugins.json"
serve --model "$PACK"
if srv_wait_health "$URL" 120 0.5 "$SRV"; then
    check "startup logs the plugin loaded" "$(grep -q '\[plugins\] loaded _example' "$LOG" && echo 1 || echo 0)"
    R="$(row t/example)"
    check "/v1/models lists the pack with the plugin badge" "$([ "$(field "$R" plugin)" = "_example" ] && echo 1 || echo 0)"
    CODE=$(curl -s -o "$SCRATCH/chat.json" -w '%{http_code}' "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"t/example","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0}')
    check "chat on the plugin's model → 200 ($CODE)" "$([ "$CODE" = "200" ] && echo 1 || echo 0)"
    TOKS=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['usage']['completion_tokens'])" "$SCRATCH/chat.json" 2>/dev/null || echo 0)
    check "it generated tokens ($TOKS)" "$([ "${TOKS:-0}" -gt 0 ] && echo 1 || echo 0)"
    STREAM=$(curl -sN "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"t/example","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0,"stream":true}')
    check "a streamed chat carries content and ends with [DONE]" "$(echo "$STREAM" | grep -q '"content":"[^"]' && echo "$STREAM" | grep -q '\[DONE\]' && ! echo "$STREAM" | grep -q '"error"' && echo 1 || echo 0)"
else
    check "server with plugins on became healthy" 0
    tail -20 "$LOG"
fi
srv_stop "$SRV"; SRV=""

echo "[4] --no-plugins: discovery skips the pack nobody claims"
serve --no-plugins
if srv_wait_health "$URL" 120 0.5 "$SRV"; then
    check "no plugin is loaded" "$(grep -q '\[plugins\] loaded' "$LOG" && echo 0 || echo 1)"
    check "the pack has no row" "$([ -z "$(row t/example)" ] && echo 1 || echo 0)"
else
    check "server with plugins off became healthy" 0
    tail -20 "$LOG"
fi

srv_stop "$SRV"; SRV=""

echo "[5] an engine plugin serves the model folder it names, on its own runtime"
(cd "$KIT/examples/_example_engine" && "$ZIG" build --prefix "$SCRATCH/out/_example_engine" --cache-dir "$SCRATCH/zig-cache") >>"$SCRATCH/build.log" 2>&1
EDYLIB="$SCRATCH/out/_example_engine/lib/lib_example_engine.dylib"
check "_example_engine builds from the kit alone" "$([ -f "$EDYLIB" ] && echo 1 || echo 0)"
EPACK="$SCRATCH/models/t/_example_engine"
mlxs plugin fixture "$EDYLIB" "$EPACK" >/dev/null 2>&1
OUT="$(mlxs plugin check "$EDYLIB" --model "$EPACK" 2>&1)"
check "plugin check --model: conformant, its probe takes the pack" "$(echo "$OUT" | grep -q 'passes the conformance suite' && echo "$OUT" | grep -q 'probes the pack' && echo 1 || echo 0)"
mlxs plugin install "$EDYLIB" >/dev/null 2>&1
check "its receipt names the folder it serves" "$(grep -q '"models":\["_example_engine"\]' "$FAKE_HOME/.mlx-serve/plugins/_example_engine.json" 2>/dev/null && echo 1 || echo 0)"
check "its receipt declares its option" "$(grep -q '"options":\[{"name":"_EXAMPLE_ENGINE_REPLY","kind":"text"' "$FAKE_HOME/.mlx-serve/plugins/_example_engine.json" 2>/dev/null && echo 1 || echo 0)"
serve
if srv_wait_health "$URL" 120 0.5 "$SRV"; then
    R="$(row t/_example_engine)"
    check "/v1/models lists the folder with the engine's badge" "$([ "$(field "$R" plugin)" = "_example_engine" ] && echo 1 || echo 0)"
    CODE=$(curl -s -o "$SCRATCH/echat.json" -w '%{http_code}' "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"t/_example_engine","messages":[{"role":"user","content":"hi"}],"max_tokens":64,"temperature":0}')
    TEXT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['choices'][0]['message']['content'])" "$SCRATCH/echat.json" 2>/dev/null)
    check "chat → 200 with the engine's reply ($CODE: $TEXT)" "$([ "$CODE" = "200" ] && [ "${TEXT#Hello from an engine plugin.}" != "$TEXT" ] && echo 1 || echo 0)"
    check "the engine, not MLX, served it" "$(grep -q '\[plugin\] _example_engine serves' "$LOG" && echo 1 || echo 0)"
    STREAM=$(curl -sN "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"t/_example_engine","messages":[{"role":"user","content":"hi"}],"max_tokens":5,"temperature":0,"stream":true}')
    check "a streamed chat stops at max_tokens and ends with [DONE]" "$(echo "$STREAM" | grep -q '"finish_reason":"length"' && echo "$STREAM" | grep -q '\[DONE\]' && ! echo "$STREAM" | grep -q '"error"' && echo 1 || echo 0)"
else
    check "server with the engine plugin became healthy" 0
    tail -20 "$LOG"
fi
srv_stop "$SRV"; SRV=""
# The app's saved value wins over the shell's, and /props says what the server set.
echo '{"enabled": true, "options": {"_example_engine": {"_EXAMPLE_ENGINE_REPLY": "Set by an option. "}}}' >"$FAKE_HOME/.mlx-serve/plugins.json"
_EXAMPLE_ENGINE_REPLY="Set by the shell. " serve
if srv_wait_health "$URL" 120 0.5 "$SRV"; then
    TEXT=$(curl -s "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"t/_example_engine","messages":[{"role":"user","content":"hi"}],"max_tokens":24,"temperature":0}' |
        python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>/dev/null)
    check "a saved option reaches the engine over the shell's value ($TEXT)" "$([ "${TEXT#Set by an option.}" != "$TEXT" ] && echo 1 || echo 0)"
    check "/props reports the option it set" "$(curl -s "$URL/props" | python3 -c "import json,sys; r=[p for p in json.load(sys.stdin)['plugins'] if p['name']=='_example_engine']; print(1 if r and r[0].get('options')=={'_EXAMPLE_ENGINE_REPLY':'Set by an option. '} else 0)" 2>/dev/null)"
else
    check "server with the option set became healthy" 0
    tail -20 "$LOG"
fi
srv_stop "$SRV"; SRV=""
echo '{"enabled": true}' >"$FAKE_HOME/.mlx-serve/plugins.json"
serve --no-plugins
if srv_wait_health "$URL" 120 0.5 "$SRV"; then
    check "--no-plugins: no row for a folder only the engine serves" "$([ -z "$(row t/_example_engine)" ] && echo 1 || echo 0)"
else
    check "server with plugins off became healthy" 0
fi
srv_stop "$SRV"; SRV=""

echo "[6] the kit's probe binds to host cells, and the binary exports every one"
(cd "$KIT/checks/outside_probe" && "$ZIG" build -Doptimize="${OPTIMIZE:-ReleaseFast}" --prefix "$SCRATCH/out/_outside_probe" --cache-dir "$SCRATCH/zig-cache") >>"$SCRATCH/build.log" 2>&1
PROBE="$SCRATCH/out/_outside_probe/lib/lib_outside_probe.dylib"
CELL='^_mlx_serve_(shared_[A-Za-z0-9_]+|kernels_resolve)$'
WANT="$(nm -u "$PROBE" 2>/dev/null | grep -E "$CELL" | sort -u)"
OWN="$(nm -gU "$PROBE" 2>/dev/null | awk '{print $3}' | grep -E "$CELL")"
HAVE="$(dyld_info -exports "$BIN" | awk '{print $2}' | grep -E "$CELL" | sort -u)"
MISSING="$(comm -23 <(echo "$WANT") <(echo "$HAVE"))"
# Every server cell (src/sdk/util/shared_cells.zig), whatever its layout hash.
UNEXPORTED="$(comm -23 <(sed -n 's/^ *\.{ "\([a-z0-9_]*\)", .*/\1/p' "$ROOT/src/sdk/util/shared_cells.zig" | sort -u) \
    <(echo "$HAVE" | sed -E 's/^_mlx_serve_shared_(tls_)?//; s/_[0-9a-f]{8}$//' | sort -u))"
check "the probe imports host cells ($(echo "$WANT" | grep -c .)) and defines none of its own" "$([ -n "$WANT" ] && [ -z "$OWN" ] && echo 1 || echo 0)"
check "the binary exports every cell the probe imports${MISSING:+ (missing: $(echo $MISSING))}" "$([ -n "$WANT" ] && [ -z "$MISSING" ] && echo 1 || echo 0)"
check "the binary exports every server cell${UNEXPORTED:+ (missing: $(echo $UNEXPORTED))}" "$([ -n "$HAVE" ] && [ -z "$UNEXPORTED" ] && echo 1 || echo 0)"

echo "[7] the probe's own test process reaches the server's facilities through Host; the binary keeps dsv41_row_qmv"
(cd "$KIT/checks/outside_probe" && "$ZIG" build gpu-test -Doptimize="${OPTIMIZE:-ReleaseFast}" -Dmlx-lib="$ROOT/lib/mlx/lib" --cache-dir "$SCRATCH/zig-cache") >>"$SCRATCH/build.log" 2>&1
GPU_RC=$?
check "the probe's gpu-test passes: an event, an allocation and row_qmv through the process's Host" "$([ $GPU_RC = 0 ] && echo 1 || echo 0)"
EXPORTS="$(dyld_info -exports "$BIN" | awk '{print $2}')"
check "the binary exports dsv41_row_qmv, which a dylib built before HostGpu.row_qmv binds" "$(grep -qx '_dsv41_row_qmv' <<<"$EXPORTS" && echo 1 || echo 0)"

echo "[8] a plugin's copy of a kit file that declares a server cell does not build, naming the cell and the copy"
# The copy keeps the server cell's name and layout (err_name_last, a []const u8): built, it would bind to the server's.
cp -R "$KIT/checks/outside_probe" "$KIT/checks/vendored_cell"
sed 's|@import("shared.zig")|@import("mlx_serve").util.shared|' "$KIT/src/sdk/util/err_name.zig" >"$KIT/checks/vendored_cell/err_name_copy.zig"
printf '\nexport fn _vendored_err_name() usize {\n    return @intFromPtr(@import("err_name_copy.zig").last_tls.get());\n}\n' >>"$KIT/checks/vendored_cell/plugin.zig"
(cd "$KIT/checks/vendored_cell" && "$ZIG" build --prefix "$SCRATCH/out/vendored_cell" --cache-dir "$SCRATCH/zig-cache") >"$SCRATCH/vendored.log" 2>&1
VBUILT=$?
[ "$VBUILT" = 0 ] && echo "    built; it binds: $(nm -u "$SCRATCH/out/vendored_cell/lib/lib_outside_probe.dylib" 2>/dev/null | grep -E "$CELL" | grep err_name)"
check "the copy does not build" "$([ "$VBUILT" != 0 ] && echo 1 || echo 0)"
check "the error names the cell, the copy and the server's file" "$(grep -qE '"err_name_last" is declared in ([a-z_0-9]+\.)?err_name_copy, not in the server.s sdk/util/err_name.zig' "$SCRATCH/vendored.log" && echo 1 || echo 0)"

echo
echo "plugin kit: $PASS passed, $FAIL failed"
[ "$FAIL" = "0" ]
