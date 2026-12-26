#!/bin/bash
# test_providers.sh — upstream chat providers (~/.mlx-serve/providers.json) end to end, no model: two Python stubs,
# one listing /v1/models and one without a list (declared `models` used); scratch HOME.
#
#   ./tests/test_providers.sh [port]
#
# Checks: listed rows with twinned context_length, disabled rows absent, chat proxied with `api_key_env` winning and
# the bare model id, de-chunked SSE relay under our head, `/v1/messages` a named 400, GET /v1/providers, rows that
# drop when a stub dies and return on reload, the `[providers]` log lines. Hermetic twins: host/api/providers.zig tests.

set -u
source "$(dirname "$0")/lib/server.sh"

PORT=${1:-8177}
BASE="http://127.0.0.1:$PORT"
PASS=0; FAIL=0; TOTAL=0

if [ ! -x "./zig-out/bin/mlx-serve" ]; then
    echo "FAIL: mlx-serve not built — run 'zig build -Doptimize=ReleaseFast' first"; exit 1
fi
command -v jq >/dev/null 2>&1 || { echo "FAIL: jq is required"; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "FAIL: python3 is required"; exit 1; }

WORK=$(mktemp -d ~/claude-tmp/providers-test.XXXXXX 2>/dev/null || mktemp -d)
FAKE_HOME="$WORK/home"; mkdir -p "$FAKE_HOME/.mlx-serve" "$WORK/models"
STUB_PORT=$((PORT + 1)); NOLIST_PORT=$((PORT + 2))

cat > "$WORK/stub.py" <<'PY'
import json, sys, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
work = Path(__file__).parent
PORT = int(sys.argv[1]); LISTS = sys.argv[2] == "list"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def anthropic(self):
        return (self.headers.get("x-api-key") == "env-key" and
                self.headers.get("anthropic-version") == "2023-06-01" and "Authorization" not in self.headers)
    def do_GET(self):
        hold = "hold" if self.path == "/v1/models" else "replacement" if self.path == "/replacement/v1/models" else None
        if hold and LISTS and (work / hold).exists():
            (work / (hold + ".probing")).touch()
            for _ in range(300):
                if not (work / hold).exists(): break
                time.sleep(0.02)
        if self.path == "/models" and (work / "root-list").exists():
            self.send_response(200); self.end_headers()
            self.wfile.write(b'{"data":[{"id":"root-model"}]}')
            return
        if self.path == "/claude/v1/models" and self.anthropic():
            self.send_response(200); self.end_headers()
            self.wfile.write(b'{"data":[{"id":"claude-test"}]}')
            return
        if self.path == "/v1/models" and LISTS and (work / "throttled").exists():
            self.send_response(429); self.end_headers()
            return
        if self.path == "/v1/models" and LISTS:
            body = json.dumps({"object": "list", "data": [{"id": "stub-model", "object": "model", "context_length": 32000}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers(); self.wfile.write(b"no such route")
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0")); req = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/claude/v1/messages" and self.anthropic():
            if req["model"] == "bad-tool":
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(b'{"id":"m","model":"x","content":[{"type":"tool_use","name":"clock"}],"stop_reason":"tool_use"}')
                return
            if req["model"] != "claude-test":
                self.send_response(429); self.end_headers(); self.wfile.write(b'{"error":{"message":"slow down"}}'); return
            if req.get("stream"):
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                def event(kind, **fields):
                    data = json.dumps(dict(type=kind, **fields))
                    self.wfile.write(f"event: {kind}\r\ndata: {data}\r\n\r\n".encode())
                event("message_start", message=dict(id="msg_a",model=req["model"],usage=dict(input_tokens=3,cache_read_input_tokens=2,cache_creation_input_tokens=1)))
                event("content_block_start", index=0, content_block=dict(type="text",text=""))
                event("content_block_delta", index=0, delta=dict(type="text_delta",text="hi"))
                event("content_block_stop", index=0)
                event("content_block_start", index=1, content_block=dict(type="tool_use",id="t1",name="weather",input={}))
                mode = req["messages"][0]["content"][0]["text"]
                if mode in ("broken","eof"):
                    event("content_block_delta", index=1, delta=dict(type="input_json_delta",partial_json='{"city":'))
                    if mode == "broken": self.wfile.write(b"data: {bad json}\n\n")
                    return
                for part in ['{"city":','"LA"}']:
                    if mode == "truncated" and part.startswith('"'): break
                    event("content_block_delta", index=2 if mode == "wrong-index" else 1, delta=dict(type="input_json_delta",partial_json=part))
                event("content_block_stop", index=1)
                event("content_block_start", index=2, content_block=dict(type="tool_use",id="t2",name="clock",input={}))
                event("content_block_stop", index=2)
                event("message_delta", delta=dict(stop_reason="tool_use"),usage=dict(output_tokens=4))
                if mode != "no-stop": event("message_stop")
                return
            assert req["cache_control"] == {"type":"ephemeral"}
            assert req["system"][0]["text"] == "help" and req["max_tokens"] == 123
            assert req["output_config"]["format"] == {"type":"json_schema","schema":{"type":"object","additionalProperties":False}}
            assert req["tools"][0]["strict"] is True
            assert req["tools"][0]["input_schema"]["type"] == "object"
            assert req["messages"][1]["content"][0]["input"] == {"city":"LA"}
            assert req["messages"][2]["content"][0]["tool_use_id"] == "old"
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(dict(id="msg_a", model=req["model"], stop_reason="tool_use",
                content=[dict(type="text",text="hi"),dict(type="tool_use",id="t1",name="weather",input=dict(city="LA"))],
                usage=dict(input_tokens=3,output_tokens=4,cache_read_input_tokens=2,cache_creation_input_tokens=1))).encode())
            return
        auth = self.headers.get("Authorization", "")
        if req.get("extension") and self.path == "/v1/chat/completions":
            assert auth == "Bearer env-key" and "x-api-key" not in self.headers and "anthropic-version" not in self.headers
            self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(req).encode()); return
        if self.path != "/v1/chat/completions":
            self.send_response(404); self.end_headers(); return
        if req.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            def chunk(s):
                b = s.encode(); self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            chunk("data: " + json.dumps({"choices": [{"delta": {"content": "hi from " + req.get("model", "?")}}]}) + "\n\n")
            chunk("data: [DONE]\n\n"); self.wfile.write(b"0\r\n\r\n")
        else:
            body = json.dumps({"model": req.get("model"), "auth": auth,
                               "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
PY

start_stub() { python3 "$WORK/stub.py" "$STUB_PORT" list >/dev/null 2>&1 & STUB_PID=$!; }
start_stub
python3 "$WORK/stub.py" "$NOLIST_PORT" nolist >/dev/null 2>&1 & NOLIST_PID=$!
# The server probes every provider ONCE at boot and then every 60 s: a stub that
# binds after that first probe reads as unreachable for a minute.
for p in $STUB_PORT $NOLIST_PORT; do
    for i in $(seq 1 50); do curl -s -o /dev/null "http://127.0.0.1:$p/" && break; sleep 0.1; done
done

cat > "$FAKE_HOME/.mlx-serve/providers.json" <<EOF
[
  {"name":"stub","url":"http://127.0.0.1:$STUB_PORT/v1/","api_key":"literal-key","api_key_env":"MLX_TEST_PROVIDER_KEY"},
  {"name":"nolist","url":"http://127.0.0.1:$NOLIST_PORT/v1","models":["declared-a","declared-b"]},
  {"name":"claude","url":"http://127.0.0.1:$STUB_PORT/claude/v1","protocol":"anthropic","prompt_caching":true,"api_key_env":"MLX_TEST_PROVIDER_KEY"},
  {"name":"off","url":"http://127.0.0.1:1/v1","enabled":false},
  {"name":"bare","url":"http://127.0.0.1:$STUB_PORT"},
  {"name":"me","url":"http://localhost:$PORT/v1"}
]
EOF

# Reject credentials in argv and options that require newer curl or /dev/fd.
export PROVIDER_TEST_CURL="$(command -v curl)"
cat > "$WORK/curl" <<'SH'
#!/bin/sh
for arg do
    case "$arg" in
        *env-key*|*literal-key*|--variable|--expand-header|@/dev/fd/*) exit 2 ;;
    esac
done
exec "$PROVIDER_TEST_CURL" "$@"
SH
chmod +x "$WORK/curl"
PATH="$WORK:$PATH" MLX_TEST_PROVIDER_KEY=env-key HOME="$FAKE_HOME" ./zig-out/bin/mlx-serve serve --port $PORT --host 127.0.0.1 \
    --log-level info --model-dir "$WORK/models" >"$WORK/server.log" 2>&1 &
SERVER_PID=$!
cleanup() {
    kill $SERVER_PID $STUB_PID $NOLIST_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null
    [ "$FAIL" -eq 0 ] && rm -rf "$WORK" || echo "artifacts: $WORK"
}
trap cleanup EXIT

srv_wait_health "$BASE" 60 1 || { echo "FAIL: server did not start"; cat "$WORK/server.log"; exit 1; }

check() { TOTAL=$((TOTAL + 1)); if [ "$2" = PASS ]; then PASS=$((PASS + 1)); echo "  PASS: $1"; else FAIL=$((FAIL + 1)); echo "  FAIL: $1 — ${3:-}"; fi; }
wait_rows() { # wait_rows <jq filter> <expected>
    for i in $(seq 1 30); do
        got=$(curl -s "$BASE/v1/models" | jq -r "$1"); [ "$got" = "$2" ] && return 0; sleep 0.5
    done; return 1
}

echo "=== providers ==="
echo "[1] listed + declared rows appear, disabled provider does not"
wait_rows '[.data[] | select(.provider=="stub") | .id] | join(",")' "stub-model@stub" && r=PASS || r=FAIL
check "listed provider row is stub-model@stub" $r "$(curl -s $BASE/v1/models | jq -c '[.data[].id]')"
row=$(curl -s "$BASE/v1/models" | jq -c '.data[] | select(.id=="stub-model@stub")')
[ "$(echo "$row" | jq -r '.context_length')" = "32000" ] && [ "$(echo "$row" | jq -r '.meta.context_length')" = "32000" ] && r=PASS || r=FAIL
check "context_length twinned top-level + meta" $r "$row"
wait_rows '[.data[] | select(.provider=="nolist") | .id] | sort | join(",")' "declared-a@nolist,declared-b@nolist" && r=PASS || r=FAIL
check "no-/v1/models provider falls back to declared rows" $r
[ "$(curl -s $BASE/v1/models | jq '[.data[] | select(.provider=="off")] | length')" = "0" ] && r=PASS || r=FAIL
check "disabled provider lists nothing" $r

wait_rows '[.data[] | select(.provider=="bare") | .id] | join(",")' "stub-model@bare" && r=PASS || r=FAIL
check "a bare host:port URL is probed at /v1 and adopted" $r "$(grep 'bare' "$WORK/server.log" | head -3)"
[ "$(curl -s $BASE/v1/providers | jq -r '.providers[] | select(.name=="bare") | .url')" = "http://127.0.0.1:$STUB_PORT/v1" ] && r=PASS || r=FAIL
check "status reports the adopted /v1 base" $r
grep -q 'skipping "me": http://localhost:'"$PORT"'/v1 is this server' "$WORK/server.log" && [ "$(curl -s $BASE/v1/providers | jq '[.providers[] | select(.name=="me")] | length')" = "0" ] && r=PASS || r=FAIL
check "this server as its own provider is refused by name" $r "$(grep '"me"' "$WORK/server.log")"

echo "[2] chat completions proxied with the env key, model suffix stripped"
resp=$(curl -s "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"stub-model@stub","messages":[{"role":"user","content":"hi"}]}')
[ "$(echo "$resp" | jq -r '.model')" = "stub-model" ] && r=PASS || r=FAIL
check "upstream saw the bare model id" $r "$resp"
[ "$(echo "$resp" | jq -r '.auth')" = "Bearer env-key" ] && r=PASS || r=FAIL
check "api_key_env outranks the literal key" $r "$resp"
# Any bare id reaches the provider — the probe is a snapshot, the provider 404s its own unknowns.
resp=$(curl -s "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"unlisted@stub","messages":[]}')
[ "$(echo "$resp" | jq -r '.model')" = "unlisted" ] && r=PASS || r=FAIL
check "unlisted model on a known provider is forwarded, not 404'd here" $r "$resp"
# Swift's JSON writers send `org\/repo`: the escaped spelling is what gets replaced.
resp=$(curl -s "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"org\/stub-model@stub","messages":[]}')
[ "$(echo "$resp" | jq -r '.model')" = "org/stub-model" ] && curl -sf "$BASE/health" >/dev/null && r=PASS || r=FAIL
check "an escaped org\\/repo id is forwarded bare and the server stays up" $r "$resp"

python3 - <<'PYBODY' | curl -sf "$BASE/v1/chat/completions" -H 'Content-Type: application/json' --data-binary @- |
import json
print(json.dumps({"model":"big@stub", "messages":[], "extension": "x"*1048576 + '\n"end"\u706c'}, indent=2))
PYBODY
    jq -e '.model=="big" and (.extension | length==1048583 and endswith("\n\"end\"\u706c"))' >/dev/null && r=PASS || r=FAIL
check "large multiline OpenAI body survives credential transport" $r

echo "[3] streaming relays de-chunked SSE"
stream=$(curl -s -N "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"declared-a@nolist","messages":[],"stream":true}')
echo "$stream" | grep -q 'hi from declared-a' && echo "$stream" | grep -q '^data: \[DONE\]' && r=PASS || r=FAIL
check "SSE body arrives with [DONE]" $r "$stream"
head=$(curl -s -N -D - -o /dev/null "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"declared-a@nolist","messages":[],"stream":true}')
echo "$head" | grep -qi '^content-type: text/event-stream' && ! echo "$head" | grep -qi 'transfer-encoding: chunked' && r=PASS || r=FAIL
check "our head: upstream content-type, no forwarded chunked framing" $r "$head"

echo "[3b] Anthropic Messages"
curl -s "$BASE/v1/models" | jq -e '.data[] | select(.id=="claude-test@claude")' >/dev/null && r=PASS || r=FAIL
check "Anthropic model probe uses the version and x-api-key headers" $r
resp=$(curl -s "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model":"claude-test@claude","max_completion_tokens":123,
    "response_format":{"type":"json_schema","json_schema":{"name":"test","schema":{"type":"object","additionalProperties":false}}},
    "tools":[{"type":"function","function":{"name":"weather","strict":true,"parameters":{"type":"object"}}}],
    "messages":[{"role":"system","content":"help"},{"role":"user","content":"hi"},
    {"role":"assistant","content":null,"tool_calls":[{"id":"old","type":"function","function":{"name":"weather","arguments":"{\"city\":\"LA\"}"}}]},
    {"role":"tool","tool_call_id":"old","content":"sunny"}]}')
jq -e '.choices[0] | .finish_reason=="tool_calls" and .message.content=="hi" and
    (.message.tool_calls[0].function.arguments | fromjson.city=="LA")' <<<"$resp" >/dev/null &&
    jq -e '.usage.total_tokens==10 and .usage.prompt_tokens_details.cached_tokens==2' <<<"$resp" >/dev/null && r=PASS || r=FAIL
check "Anthropic tool history, response and cached usage" $r "$resp"
stream=$(curl -sN "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"claude-test@claude","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}')
sed -n 's/^data: {/{/p' <<<"$stream" | jq -se '
    .[0].choices[0].delta.role=="assistant" and .[1].choices[0].delta.content=="hi" and
    ([.[].choices[0].delta.tool_calls[]?] | .[0].index==0 and .[0].id=="t1" and
    length==2 and (.[0].function.arguments | fromjson.city=="LA") and
    .[1].index==1 and .[1].id=="t2" and .[1].function.arguments=="{}") and
    .[-2].choices[0].finish_reason=="tool_calls" and .[-1].usage.total_tokens==10 and .[-1].usage.prompt_tokens_details.cached_tokens==2' >/dev/null &&
    grep -q '^data: \[DONE\]' <<<"$stream" && r=PASS || r=FAIL
check "Anthropic SSE emits each validated tool call once" $r "$stream"
code=$(curl -s -o "$WORK/error.json" -w '%{http_code}' "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"busy@claude","messages":[{"role":"user","content":"hi"}]}')
[ "$code" = 429 ] && grep -q 'slow down' "$WORK/error.json" && r=PASS || r=FAIL
check "Anthropic HTTP error survives" $r

code=$(curl -s -o "$WORK/invalid.json" -w '%{http_code}' "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"claude-test@claude","messages":[{"role":"assistant","tool_calls":[{"id":"t","function":{"name":"f","arguments":"oops"}}]}]}')
[ "$code" = 400 ] && grep -q 'Anthropic' "$WORK/invalid.json" && r=PASS || r=FAIL
check "invalid tool arguments fail locally with 400" $r

code=$(curl -s -o "$WORK/tool.json" -w '%{http_code}' "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"bad-tool@claude","messages":[{"role":"user","content":"hi"}]}')
[ "$code" = 502 ] && grep -q 'invalid_provider_response' "$WORK/tool.json" && r=PASS || r=FAIL
check "nonstreaming incomplete tool call is rejected" $r "$code"
for mode in eof broken no-stop truncated wrong-index; do
    stream=$(curl -sN "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"claude-test@claude","messages":[{"role":"user","content":"'"$mode"'"}],"stream":true}')
    grep -q '"error".*"message"' <<<"$stream" && ! grep -Eq '\[DONE\]|"finish_reason":"tool_calls"' <<<"$stream" && r=PASS || r=FAIL
    check "Anthropic incomplete stream ($mode) terminates with an error" $r "$stream"
done
for field in '"n":2' '"response_format":{"type":"json_object"}'; do
    code=$(curl -s -o "$WORK/bad.json" -w '%{http_code}' "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"claude-test@claude","messages":[{"role":"user","content":"hi"}],'"$field"'}')
    [ "$code" = 400 ] && grep -q "$(cut -d'"' -f2 <<<"$field")" "$WORK/bad.json" && r=PASS || r=FAIL
    check "Anthropic refuses unsupported $field" $r "$code"
done
passthrough() {
    curl -sf "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"x@'"$1"'","messages":[],"extension":{"foo":"bar"},"n":2,"response_format":{"type":"json_object"},"tools":[{"type":"function","function":{"name":"f","strict":true}}]}' |
        jq -e '.model=="x" and .cache_control==null and .n==2 and .extension.foo=="bar" and .response_format.type=="json_object" and .tools[0].function.strict' >/dev/null
}
passthrough stub && r=PASS || r=FAIL
check "legacy OpenAI keeps extensions and constraints" $r

echo "[4] other surfaces refuse by name"
code=$(curl -s -o "$WORK/msg.json" -w '%{http_code}' "$BASE/v1/messages" -H 'Content-Type: application/json' \
    -d '{"model":"stub-model@stub","max_tokens":5,"messages":[{"role":"user","content":"hi"}]}')
[ "$code" = "400" ] && grep -q 'chat/completions only' "$WORK/msg.json" && r=PASS || r=FAIL
check "/v1/messages on a provider model is a named 400" $r "$code $(cat $WORK/msg.json)"

echo "[5] status + reload"
# Pause discovery to check the cached list and endpoint during reload.
touch "$WORK/hold"
curl -sf -X POST "$BASE/v1/providers/reload" >/dev/null
for i in $(seq 1 60); do [ -f "$WORK/hold.probing" ] && break; sleep 0.05; done
[ -f "$WORK/hold.probing" ] && curl -sf "$BASE/v1/models" | jq -e '.data[] | select(.id=="stub-model@bare")' >/dev/null && r=PASS || r=FAIL
check "unchanged bare OpenAI provider remains visible during reload" $r
curl -sf "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"stub-model@bare","messages":[]}' | jq -e '.model=="stub-model"' >/dev/null && r=PASS || r=FAIL
check "chat uses the adopted /v1 base before the next probe" $r
st=$(curl -s "$BASE/v1/providers")
[ "$(echo "$st" | jq -r '.providers[] | select(.name=="stub") | .up')" = "true" ] && [ "$(echo "$st" | jq -r '.providers[] | select(.name=="nolist") | .models')" = "2" ] && r=PASS || r=FAIL
check "GET /v1/providers reports up + model counts" $r "$st"
# Hold the new probe until we can verify that the stale result was discarded.
config="$FAKE_HOME/.mlx-serve/providers.json"
cp "$config" "$WORK/original.json"
touch "$WORK/replacement"
jq 'map(if .name=="stub" then .url=(.url | sub("/v1/$";"/replacement/v1")) else . end)' "$WORK/original.json" >"$config"
curl -sf -X POST "$BASE/v1/providers/reload" >/dev/null
rm -f "$WORK/hold"
for i in $(seq 1 60); do [ -f "$WORK/replacement.probing" ] && break; sleep 0.05; done
[ -f "$WORK/replacement.probing" ] && curl -sf "$BASE/v1/providers" |
    jq -e '.providers[] | select(.name=="stub" and .models==0 and .probed==false)' >/dev/null && r=PASS || r=FAIL
check "a delayed probe cannot repopulate a replaced provider" $r
rm -f "$WORK/replacement"
mv "$WORK/original.json" "$config"
jq 'map(if .name=="claude" then .protocol="openai" | .url=(.url | sub("/claude/v1";"/v1")) else . end)' \
    "$FAKE_HOME/.mlx-serve/providers.json" > "$WORK/reloaded.json"
mv "$WORK/reloaded.json" "$FAKE_HOME/.mlx-serve/providers.json"
curl -s -X POST "$BASE/v1/providers/reload" >/dev/null
# Wait for both probes so an unprobed empty list cannot look like an outage.
wait_rows '[.data[] | select(.provider=="claude" or .provider=="stub") | .id] | sort | join(",")' "stub-model@claude,stub-model@stub" && passthrough claude && r=PASS || r=FAIL
check "switching a live provider to OpenAI updates models, endpoint and headers" $r
kill $STUB_PID; wait $STUB_PID 2>/dev/null
code=$(curl -s -o "$WORK/refused.json" -w '%{http_code}' "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"x@stub","messages":[]}')
[ "$code" = 502 ] && grep -q 'provider_connection_refused' "$WORK/refused.json" && grep -q "127.0.0.1:$STUB_PORT" "$WORK/refused.json" && r=PASS || r=FAIL
check "dead endpoint is reported before the next probe" $r "$code"
curl -s -X POST "$BASE/v1/providers/reload" >/dev/null
wait_rows '[.data[] | select(.provider=="stub")] | length' "0" && r=PASS || r=FAIL
check "a dead provider drops its rows after reload" $r
st=$(curl -s "$BASE/v1/providers")
[ "$(echo "$st" | jq -r '.providers[] | select(.name=="stub") | .down')" = "refused" ] && r=PASS || r=FAIL
check "GET /v1/providers names why a dead provider is down (nothing listening)" $r "$st"
start_stub; sleep 0.5
curl -s -X POST "$BASE/v1/providers/reload" >/dev/null
wait_rows '[.data[] | select(.provider=="stub") | .id] | join(",")' "stub-model@stub" && r=PASS || r=FAIL
check "rows return once the provider is back" $r
touch "$WORK/throttled"
curl -sf -X POST "$BASE/v1/providers/reload" >/dev/null
for i in $(seq 1 50); do
    url=$(curl -s "$BASE/v1/providers" | jq -r '.providers[] | select(.name=="bare" and .probed) | .url')
    [ -n "$url" ] && break
    sleep 0.1
done
[ "$url" = "http://127.0.0.1:$STUB_PORT/v1" ] && r=PASS || r=FAIL
check "a rate-limited model probe keeps the working OpenAI chat path" $r "$url"
rm "$WORK/throttled"
touch "$WORK/root-list"
curl -sf -X POST "$BASE/v1/providers/reload" >/dev/null
wait_rows '[.data[] | select(.provider=="bare") | .id] | join(",")' "root-model@bare" &&
    [ "$(curl -s "$BASE/v1/providers" | jq -r '.providers[] | select(.name=="bare") | .url')" = "http://127.0.0.1:$STUB_PORT" ] && r=PASS || r=FAIL
check "reload rediscovers a configured OpenAI root after adopting /v1" $r
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"unknown-test@nobody","messages":[]}')
[ "$code" != "200" ] && ! grep -q 'proxy "unknown-test"' "$WORK/server.log" && r=PASS || r=FAIL
check "an unknown @suffix is not a provider (never proxied; the local no-model error stands)" $r "$code"
grep -q '\[providers\] stub: up, 1 models (listed)' "$WORK/server.log" && grep -q '\[providers\] nolist: up, 2 models (declared)' "$WORK/server.log" && r=PASS || r=FAIL
check "log names listed vs declared" $r "$(grep providers "$WORK/server.log" | head -5)"

echo; echo "$PASS/$TOTAL passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
