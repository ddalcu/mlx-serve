#!/bin/bash
# QWEN4_W8A8_MODEL=<35B pack> BINARY=./zig-out/bin/mlx-serve bash tests/test_qwen4_w8a8.sh [port]
set -euo pipefail
source "$(dirname "$0")/_lib_models.sh"
source "$(dirname "$0")/lib/server.sh"
MODEL="${QWEN4_W8A8_MODEL:-$(find_model mlx-community/Qwen4-35B-A3B-oQ4e-mtp ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit || true)}"
BIN="${BINARY:-./zig-out/bin/mlx-serve}"
PORT="${1:-11494}"
U="http://127.0.0.1:$PORT"
[ -f "$MODEL/config.json" ] || { echo "SKIP missing Qwen4-35B pack"; exit 0; }
sysctl -n machdep.cpu.brand_string 2>/dev/null | grep -Eq 'Apple M([5-9]|[1-9][0-9])' || { echo "SKIP needs NAX"; exit 0; }
MODEL_HEADROOM_GB=34 model_fits "$MODEL" || { echo "SKIP insufficient room for expert copies"; exit 0; }
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null; then echo "Port $PORT busy"; exit 1; fi
WORK=$(mktemp -d)
PID=
trap 'srv_stop "$PID"; rm -rf "$WORK"' EXIT

ask() {
    jq -nc --arg content "$1" '{messages:[{role:"user",content:$content}],temperature:0,max_tokens:32,enable_thinking:false}' |
        curl -fsS -m 300 "$U/v1/chat/completions" -H 'Content-Type: application/json' --data-binary @-
}

pad=$(jq -nr '[range(160) | "The weather on day \(.) was clear."] | join(" ")')
mkdir -p "$WORK/.mlx-serve"
for mode in packed linears experts override limited exact; do
    expected=$mode
    request=
    case "$mode" in
        packed) flags=(--w8a8); expected=off ;;
        linears) flags=(--no-w8a8 --qwen4-w8a8) ;;
        experts) flags=(--qwen4-w8a8=experts) ;;
        override) flags=(--no-w8a8); request=experts; expected=experts ;;
        limited) flags=(--no-ple-gpu --max-resident-mem 45GB); request=experts; expected=off ;;
        exact) flags=(--qwen4-w8a8=experts); request=off; expected=off ;;
    esac
    if [[ -n "$request" ]]; then
        jq -n --arg path "$MODEL" --arg mode "$request" '{($path):{qwen4_w8a8:$mode}}' > "$WORK/.mlx-serve/model-settings.json"
    fi
    log="$WORK/$mode.log"
    HOME="$WORK" "$BIN" --serve --host 127.0.0.1 --port "$PORT" --model "$MODEL" --ctx-size 8192 \
        --prefix-cache-entries 0 --no-mtp --no-pld --log-level info "${flags[@]}" > "$log" 2>&1 &
    PID=$!
    srv_wait_health "$U" 300 1 "$PID" || { tail -20 "$log"; exit 1; }
    curl -fsS "$U/v1/models" | jq -e --arg mode "$expected" 'any(.data[]; .loaded and .meta.qwen4_w8a8 == $mode)' >/dev/null \
        || { echo "FAIL $mode expected loaded mode $expected"; tail -30 "$log"; exit 1; }
    answer=$(ask "What is the capital of France? One word." | jq -er '.choices[0].message.content')
    if [ "$mode" = packed ]; then ref="$answer"; fi
    [[ "$answer" == "$ref" && "$answer" == *Paris* ]]
    ! grep -qF '[w8a8] engaged' "$log" || { echo "Unexpected short prompt acceleration"; exit 1; }
    ask "$pad The secret code is PELICAN-42. $pad What is the secret code? Reply with the code alone." |
        jq -e '(.usage.prompt_tokens > 2048) and (.choices[0].message.content | contains("PELICAN-42"))' >/dev/null
    linear=off; routed=off
    grep -qF '[w8a8] engaged: NAX int8 x int8' "$log" && linear=on
    grep -qF '[qwen4-w8a8] routed experts engaged' "$log" && routed=on
    case "$expected/$linear/$routed" in
        off/off/off|linears/on/off|experts/on/on) echo "PASS $mode" ;;
        *) echo "FAIL $mode linears=$linear routed=$routed"; tail -25 "$log"; exit 1 ;;
    esac
    srv_stop "$PID"
    PID=
done
