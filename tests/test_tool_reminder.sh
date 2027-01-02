#!/usr/bin/env bash
# `tool_reminder` in model-settings.json: its text stands behind every batch of tool results, in requests with tools only,
# on /v1/chat/completions and /v1/messages, whether the file names it before the server starts or at a reload. Counted in
# prompt tokens against the same model without the setting.
#
# Runs under a private HOME so the real settings file is never touched. Skips without the model.
#
# Usage: ./tests/test_tool_reminder.sh [port]    (MODEL=folder or .gguf, BINARY=mlx-serve)
set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
source "$(dirname "$0")/_lib_models.sh"
PORT="${1:-11386}"
BIN="${BINARY:-$(cd "$(dirname "$0")/.." && pwd)/zig-out/bin/mlx-serve}"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }
MODEL="${MODEL:-$(find_model mlx-community/Qwen3.5-0.8B-MLX-4bit mlx-community/Qwen3.5-4B-MLX-4bit)}"
[ -n "$MODEL" ] || { echo "SKIP: needs a local chat model (MODEL=folder)"; exit 0; }

FAKE_HOME="$(mktemp -d)"
mkdir -p "$FAKE_HOME/.mlx-serve"
SRV=""
cleanup() {
    [ -n "$SRV" ] && kill "$SRV" 2>/dev/null
    srv_preclean "$PORT"
    rm -rf "$FAKE_HOME"
}
trap cleanup EXIT
srv_preclean "$PORT"
sleep 0.5
# The server starts with the setting there: the start and a reload hand it on in different places.
SETTINGS="$FAKE_HOME/.mlx-serve/model-settings.json"
TEXT="Say which files are left. Say which files are left. "
python3 -c 'import json, sys; print(json.dumps({sys.argv[1]: {"tool_reminder": sys.argv[2]}}))' "$MODEL" "$TEXT" >"$SETTINGS"
HOME="$FAKE_HOME" "$BIN" --serve --model "$MODEL" --ctx-size 8192 --port "$PORT" --log-file off >"$FAKE_HOME/server.log" 2>&1 &
SRV=$!
srv_wait_health "http://127.0.0.1:$PORT" 240 0.5 "$SRV" || { echo "FAIL: server never became healthy"; tail -5 "$FAKE_HOME/server.log"; exit 1; }

python3 - "http://127.0.0.1:$PORT" "$MODEL" "$SETTINGS" "$TEXT" <<'PY'
import json, sys, urllib.request

base, model, settings, text = sys.argv[1:]
failed = 0


def post(path, body):
    r = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as a:
        return json.load(a)


SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}


def chat(steps, tools=True):
    turns = [{"role": "user", "content": "Read the files."}]
    for i in range(steps):
        call = {"id": f"call{i:05d}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"{i}.txt"})}}
        turns += [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": call["id"], "content": f"line {i}"}]
    body = {"messages": turns, "max_tokens": 1, "temperature": 0}
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": "read_file", "description": "Reads a file", "parameters": SCHEMA}}]
    return post("/v1/chat/completions", body)["usage"]["prompt_tokens"]


def messages(steps):
    turns = [{"role": "user", "content": "Read the files."}]
    for i in range(steps):
        turns += [{"role": "assistant", "content": [{"type": "tool_use", "id": f"toolu{i:05d}", "name": "read_file", "input": {"path": f"{i}.txt"}}]},
                  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu{i:05d}", "content": f"line {i}"}]}]
    u = post("/v1/messages", {"messages": turns, "max_tokens": 1, "temperature": 0, "tools": [{"name": "read_file", "description": "Reads a file", "input_schema": SCHEMA}]})["usage"]
    return sum(u.get(k, 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))


def counts():
    return [chat(n) for n in range(4)], [messages(n) for n in range(4)], chat(3, tools=False)


def load(override):
    with open(settings, "w") as f:
        json.dump({model: override}, f)
    post("/v1/unload-model", {"model": model})
    post("/v1/load-model", {"model": model})
    return counts()


def check(what, ok):
    global failed
    failed += not ok
    print(f"  {'PASS' if ok else 'FAIL'} {what}")


start = counts()
plain = load({})
short, long = (load({"tool_reminder": text * k}) for k in (1, 4))
check(f"the setting there at the start counts as after a reload ({start[0][3]} and {short[0][3]} tokens, {plain[0][3]} without)", start == short != plain)
for api, name in enumerate(("/v1/chat/completions", "/v1/messages")):
    more, most = ([a - b for a, b in zip(x[api], plain[api])] for x in (short, long))
    check(f"{name}: nothing before the first tool result ({more[0]} tokens more)", more[0] == 0)
    check(f"{name}: one reminder a step ({more[1:]} tokens more)", more[1] > 0 and all(abs(more[n] - n * more[1]) <= n for n in (2, 3)))
    check(f"{name}: it is the setting's text ({most[3]} tokens more when it is four times as long)", most[3] > 2 * more[3] > 0)
check("a request without tools has none", plain[2] == short[2] == long[2])
sys.exit(failed > 0)
PY
RC=$?
[ "$RC" = 0 ] && echo "PASS: tool_reminder" || { grep -a -m1 'tool_reminder is off' "$FAKE_HOME/server.log"; echo "FAIL: tool_reminder"; }
exit "$RC"
