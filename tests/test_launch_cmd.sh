#!/bin/bash
# test_launch_cmd.sh — `mlx-serve launch <agent>`: an unknown agent errors naming the choices; no server + --no-start
# prints how to start one (exit 1, never a hang); against a live server `--print` for omp, codex, claude, opencode
# and zcode writes configs that carry the server's ADVERTISED context, never a
# hardcoded one (omp contextWindow + PI_CODING_AGENT_DIR; codex `-c model_context_window` + wire_api "responses" on
# the launch line, nothing in CODEX_HOME; claude CLAUDE_CODE_MAX_CONTEXT_TOKENS + the derived output budget; zcode
# provider_config.json contextWindow + baseUrl); extras after `--` ride the invocation line shell-quoted. Configs land
# in ~/.mlx-serve/<agent>/, never a user's real agent config.
#
#   ./tests/test_launch_cmd.sh [model_dir] [port]   # any small chat model (default Qwen3.5-0.8B); SKIPs without one
#
# Hermetic twins: builder/budget/arg-parse tests in host/launch/launch.zig; Swift twin CLISetupInstructionsTests.
# codex's own home stays untouched: CODEX_HOME points at an empty temp dir that must stay empty.

set -u
source "$(dirname "$0")/lib/server.sh"

MODEL_DIR=${1:-~/.mlx-serve/models/mlx-community/Qwen3.5-0.8B-MLX-4bit}
PORT=${2:-8097}
BASE="http://127.0.0.1:$PORT"
BIN=./zig-out/bin/mlx-serve
PASS=0
FAIL=0
TOTAL=0

if [ ! -d "$MODEL_DIR" ]; then
    echo "SKIP: Model not found at $MODEL_DIR"
    exit 0
fi
if [ ! -x "$BIN" ]; then
    echo "FAIL: mlx-serve not built — run 'zig build -Doptimize=ReleaseFast' first"
    exit 1
fi

MODEL_DIR=$(cd "$MODEL_DIR" && pwd -P) || exit 1
SCRATCH=$(mktemp -d) || exit 1
export HOME="$SCRATCH/home" CODEX_HOME="$SCRATCH/codex"
mkdir -p "$HOME" "$CODEX_HOME" || exit 1

run_test() {
    TOTAL=$((TOTAL+1))
    if [ "$2" = PASS ]; then PASS=$((PASS+1)); echo "  PASS: $1"
    else FAIL=$((FAIL+1)); echo "  FAIL: $1 — $3"; fi
}

# ── [1] unknown agent ──
OUT=$("$BIN" launch not-an-agent 2>&1)
if [ $? -ne 0 ] && echo "$OUT" | grep -q "claude" && echo "$OUT" | grep -q "aider"; then
    run_test "unknown agent errors naming the choices" PASS
else
    run_test "unknown agent errors naming the choices" FAIL "$OUT"
fi

if OUT=$("$BIN" launch --help) && [[ "$OUT" == *chatgpt* && "$OUT" == *codex-cli* ]]; then
    run_test "launch --help lists Codex aliases" PASS
else
    run_test "launch --help lists Codex aliases" FAIL "$OUT"
fi

# ── [2] no server, --no-start ──
OUT=$("$BIN" launch omp --no-start --url http://127.0.0.1:59999 2>&1)
if [ $? -ne 0 ] && echo "$OUT" | grep -qi "mlx-serve serve"; then
    run_test "dead server + --no-start instructs how to start one" PASS
else
    run_test "dead server + --no-start instructs how to start one" FAIL "$OUT"
fi

echo "Starting server..."
mkdir -p "${TMPDIR:?set TMPDIR to a workspace scratch directory}"
"$BIN" --model "$MODEL_DIR" --serve --port "$PORT" >"$TMPDIR/mlx-serve-launch-test.log" 2>&1 &
SERVER_PID=$!
cleanup() { kill $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null; rm -rf "$SCRATCH"; }
trap cleanup EXIT
srv_wait_health "$BASE" 40 1 "$SERVER_PID" || { echo "FAIL: server did not start"; exit 1; }

MODEL_ID=$(basename "$MODEL_DIR")
ADV_CTX=$(curl -s "$BASE/v1/models" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
print((r["data"][0].get("meta") or {}).get("context_length") or 0)
')

# ── [3] omp --print ──
OUT=$("$BIN" launch omp --print --url "$BASE" 2>&1)
OK=1
echo "$OUT" | grep -q 'export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/omp"' || OK=0
echo "$OUT" | grep -q "omp --model mlx/$MODEL_ID" || OK=0
grep -q "contextWindow: $ADV_CTX" ~/.mlx-serve/omp/models.yml || OK=0
grep -q "baseUrl: $BASE/v1" ~/.mlx-serve/omp/models.yml || OK=0
if [ "$OK" = 1 ]; then
    run_test "omp script + models.yml carry the advertised context" PASS
else
    run_test "omp script + models.yml carry the advertised context" FAIL "$OUT"
fi

# ── [4] codex --print ──
OUT=$("$BIN" launch codex --print --url "$BASE" 2>&1)
OK=1
echo "$OUT" | grep -q 'CODEX_HOME' && OK=0
echo "$OUT" | grep -q -- "-c 'model_providers.mlx.wire_api=\"responses\"'" || OK=0
echo "$OUT" | grep -q -- "-c model_context_window=$ADV_CTX" || OK=0
echo "$OUT" | grep -q -- "-c 'model_providers.mlx.base_url=\"$BASE/v1\"'" || OK=0
# the instructions override is gated at exec time and only used when the file exists
echo "$OUT" | grep -q 'MLX_SERVE_CODEX_MODEL_INSTRUCTIONS' || OK=0
echo "$OUT" | grep -q 'model_instructions_file' || OK=0
echo "$OUT" | grep -qF '[ -f "$HOME/.mlx-serve/codex/model-instructions.md" ]' || OK=0
[ -z "$(ls -A "$CODEX_HOME")" ] || OK=0
if [ "$OK" = 1 ]; then
    run_test "codex -c overrides target /v1/responses with the advertised context" PASS
else
    run_test "codex -c overrides target /v1/responses with the advertised context" FAIL "$OUT"
fi

# Run each layout in isolation so the other cannot mask a missing fallback.
SCRIPT=$("$BIN" launch codex-cli --print --url "$BASE" | sed 's|"/Applications/|"$HOME/no-system-apps/|g')
for REL in ChatGPT.app/Contents/Resources/codex-cli/bin/codex Codex.app/Contents/Resources/codex; do
    PROBE="$SCRATCH/isolated home/Applications/$REL"
    mkdir -p "$(dirname "$PROBE")"
    printf '%s\n' '#!/bin/sh' 'echo "$0"' > "$PROBE"
    chmod +x "$PROBE"
    FOUND=$(HOME="$SCRATCH/isolated home" PATH=/usr/bin:/bin /bin/sh -c "$SCRIPT")
    if [ "$FOUND" = "$PROBE" ]; then
        run_test "codex-cli resolves $REL" PASS
    else
        run_test "codex-cli resolves $REL" FAIL "$FOUND"
    fi
    rm -f "$PROBE"
done

# ── [5] claude --print ──
OUT=$("$BIN" launch claude --print --url "$BASE" 2>&1)
EXPECT_OUT=$(python3 -c "print(min(65536, max(1024, $ADV_CTX // 2)))")
OK=1
echo "$OUT" | grep -q "export ANTHROPIC_BASE_URL='$BASE'" || OK=0
echo "$OUT" | grep -q "export CLAUDE_CODE_MAX_OUTPUT_TOKENS=$EXPECT_OUT" || OK=0
# Without this, Claude Code assumes 200k for an off-catalog model and
# auto-compacts there — a 786k server driven as a 200k one.
echo "$OUT" | grep -q "export CLAUDE_CODE_MAX_CONTEXT_TOKENS=$ADV_CTX" || OK=0
echo "$OUT" | grep -qF 'claude --plugin-dir "$HOME/.mlx-serve/claude/plugin" --model '"$MODEL_ID" || OK=0
if [ "$OK" = 1 ]; then
    run_test "claude script is env-only with the advertised context + derived output budget" PASS
else
    run_test "claude script is env-only with the advertised context + derived output budget" FAIL "$OUT"
fi

# ── [6] passthrough args ──
OUT=$("$BIN" launch codex --print --url "$BASE" -- resume 2>&1)
if echo "$OUT" | grep -q -- "codex_launch 'resume'"; then
    run_test "extra args after -- ride the agent invocation" PASS
else
    run_test "extra args after -- ride the agent invocation" FAIL "$OUT"
fi

# ── [7] launch opencode --print: model pinned inline, standalone, no ~/.mlx-serve/opencode dir ──
OUT=$("$BIN" launch opencode --print --url "$BASE" 2>&1)
OK=1
echo "$OUT" | grep -q 'export OPENCODE_CONFIG_CONTENT=' || OK=0
echo "$OUT" | grep -q '^opencode --standalone$' || OK=0
echo "$OUT" | grep -q -- '--model mlx/' && OK=0
echo "$OUT" | grep -q "\"model\": \"mlx/$MODEL_ID\"" || OK=0
[ -e "$HOME/.mlx-serve/opencode" ] && OK=0
if [ "$OK" = 1 ]; then
    run_test "launch opencode: model pinned inline, standalone, no ~/.mlx-serve/opencode dir" PASS
else
    run_test "launch opencode: model pinned inline, standalone, no ~/.mlx-serve/opencode dir" FAIL "$OUT"
fi

# ── [8] zcode --print ──
OUT=$("$BIN" launch zcode --print --url "$BASE" 2>&1)
OK=1
echo "$OUT" | grep -q 'export ZCODE_DATA_BASE_DIR="$HOME/.mlx-serve/zcode"' || OK=0
echo "$OUT" | grep -q 'export ZCODE_PERSONAL_PROVIDER_CONFIG_FILE="$HOME/.mlx-serve/zcode/provider_config.json"' || OK=0
echo "$OUT" | grep -q '^zcode$' || OK=0
python3 -c "
import json, sys
with open(sys.argv[1]) as f:
    c = json.load(f)['config']
base, model, ctx = sys.argv[2], sys.argv[3], int(sys.argv[4])
assert c['providerConfigRules']['providerRules'][0]['config']['api']['baseUrl'] == base + '/v1', c
assert c['defaultModelSelection']['modelId'] == model, c
rule = [r for r in c['modelConfigRules']['providerModelRules'] if r['modelId'] == model]
assert rule and rule[0]['config']['properties']['contextWindow'] == ctx, rule
" "$HOME/.mlx-serve/zcode/provider_config.json" "$BASE" "$MODEL_ID" "$ADV_CTX" || OK=0
if [ "$OK" = 1 ]; then
    run_test "zcode script + provider_config.json carry the advertised context" PASS
else
    run_test "zcode script + provider_config.json carry the advertised context" FAIL "$OUT"
fi

echo ""
echo "=== Result: $PASS/$TOTAL passed ==="
[ "$FAIL" -eq 0 ]
