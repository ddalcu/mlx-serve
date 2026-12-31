#!/bin/bash
# test_prefix_cache_valkey.sh — End-to-end Valkey/Redis remote prefix-cache tier check.
source "$(dirname "$0")/_lib_models.sh"
set -e
source "$(dirname "$0")/lib/server.sh"

MODEL="${1:-$(find_fitting_model mlx-community/gemma-4-e4b-it-4bit mlx-community/Qwen3.5-0.8B-MLX-4bit ddalcu/NemoChonk-Nano-95B-A7B-Preview-MLX-Serve-MXFP4-8bit || true)}"
PORT="${2:-8097}"
BASE="http://127.0.0.1:$PORT"
if [ -z "$MODEL" ] || [ ! -d "$MODEL" ]; then
    echo "SKIP test_prefix_cache_valkey: no fitting model found."
    exit 0
fi

BINARY="${MLX_SERVE_BINARY:-${MLX_SERVE_BIN:-./zig-out/bin/mlx-serve}}"
if [ ! -x "$BINARY" ]; then
    echo "FAIL $BINARY not found."
    exit 1
fi

srv_preclean "$PORT"
mkdir -p "$HOME/claude-tmp"
SCRATCH_HOME=$(mktemp -d "$HOME/claude-tmp/prefix-valkey.XXXXXX")
LOGFILE="$SCRATCH_HOME/server.log"
VK_PORT_FILE="$SCRATCH_HOME/vk.port"
SERVER_PID=""
VK_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ]; then
        srv_stop "$SERVER_PID" || true
    fi
    if [ -n "$VK_PID" ]; then
        kill "$VK_PID" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    rm -rf "$SCRATCH_HOME"
}
trap cleanup EXIT

VK_PASS="valkey-test-secret"
if [ -n "${VALKEY_TEST_ENDPOINT:-}" ]; then
    VK_ENDPOINT="$VALKEY_TEST_ENDPOINT"
    VK_PASS="${MLX_SERVE_VALKEY_PASSWORD:-}"
else
    python3 - "$VK_PORT_FILE" "$VK_PASS" <<'PY' &
import socketserver
import sys

port_file, pw = sys.argv[1:3]
kv = {}
hashes = {}


class Srv(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        authed = not pw
        while True:
            hdr = self.rfile.readline()
            if not hdr or not hdr.startswith(b"*"):
                return
            args = []
            for _ in range(int(hdr[1:])):
                blen = int(self.rfile.readline()[1:])
                args.append(self.rfile.read(blen + 2)[:-2])
            cmd = args[0].upper()
            if cmd == b"AUTH":
                authed = args[-1].decode("latin1") == pw
                out = b"+OK\r\n" if authed else b"-ERR\r\n"
            elif not authed:
                out = b"-NOAUTH\r\n"
            elif cmd == b"SET":
                kv[args[1]] = args[2]
                out = b"+OK\r\n"
            elif cmd == b"GET":
                blob = kv.get(args[1])
                out = b"$-1\r\n" if blob is None else f"${len(blob)}\r\n".encode() + blob + b"\r\n"
            elif cmd == b"HSET":
                h = hashes.setdefault(args[1], {})
                added = int(args[2] not in h)
                h[args[2]] = args[3]
                out = f":{added}\r\n".encode()
            elif cmd == b"HDEL":
                out = f":{int(hashes.get(args[1], {}).pop(args[2], None) is not None)}\r\n".encode()
            elif cmd == b"HKEYS":
                keys = list(hashes.get(args[1], {}))
                body = b"".join(f"${len(k)}\r\n".encode() + k + b"\r\n" for k in keys)
                out = f"*{len(keys)}\r\n".encode() + body
            else:
                out = b":1\r\n"
            self.wfile.write(out)


srv = Srv(("127.0.0.1", 0), Handler)
with open(port_file, "w") as fp:
    fp.write(str(srv.server_address[1]))
srv.serve_forever()
PY
    VK_PID=$!
    for _ in $(seq 1 50); do
        [ -s "$VK_PORT_FILE" ] && break
        sleep 0.1
    done
    VK_ENDPOINT="127.0.0.1:$(cat "$VK_PORT_FILE")"
fi

start_server() {
    : > "$LOGFILE"
    HOME="$SCRATCH_HOME" MLX_SERVE_VALKEY_PASSWORD="$VK_PASS" "$BINARY" \
        --model "$MODEL" --serve --port "$PORT" --metrics \
        --ctx-size 8192 --no-pld --no-mtp --log-level info \
        --prefix-cache-disk off "$@" > "$LOGFILE" 2>&1 &
    SERVER_PID=$!
    srv_wait_health "$BASE" 120 1 "$SERVER_PID" || {
        tail -25 "$LOGFILE"
        return 1
    }
    for _ in $(seq 1 150); do
        grep -q '\[hot-cache\] pack identity:' "$LOGFILE" && break
        sleep 0.2
    done
}

stop_server() {
    srv_stop "$SERVER_PID"
    SERVER_PID=""
    sleep 1
}

fail() {
    echo "FAIL $1"
    tail -20 "$LOGFILE" 2>/dev/null || true
    exit 1
}

LONG_PROMPT=$(python3 - <<'PY'
lines = ["Review log:"]
for i in range(1, 95):
    lines.append(f"Entry {i}: sub {i % 17} st {i * 31 % 997} lat {i * 7 % 131} ms crc {i * i % 9973}.")
lines.append("Which sub is in Entry 42? One sentence.")
print("\n".join(lines))
PY
)

fire_long() {
    python3 - "$BASE" "$LONG_PROMPT" <<'PY'
import json
import sys
import urllib.request

payload = {
    "model": "mlx-serve",
    "messages": [{"role": "user", "content": sys.argv[2]}],
    "max_tokens": 24,
    "temperature": 0.0,
    "enable_thinking": False,
    "stream": False,
}
req = urllib.request.Request(
    sys.argv[1] + "/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
msg = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]
text = ((msg.get("reasoning_content") or "") + " " + (msg.get("content") or "")).strip()
print(text.replace("\n", " "))
PY
}

NS="ci-cluster-$$"
start_server --prefix-cache-valkey "$VK_ENDPOINT" --prefix-cache-valkey-namespace "$NS"
CONTENT1=$(fire_long)
for _ in $(seq 1 50); do
    grep -q '\[valkey-cache\] stored' "$LOGFILE" && break
    sleep 0.2
done
grep -q '\[valkey-cache\] stored' "$LOGFILE" || fail "no [valkey-cache] stored log line"
python3 - "$BASE" <<'PY' || fail "props/metrics missing Valkey store counters"
import json, sys, urllib.request
props = json.load(urllib.request.urlopen(sys.argv[1] + "/props", timeout=10))
assert props["settings"]["prefix_cache"]["valkey_enabled"] is True, props["settings"]["prefix_cache"]
m = json.load(urllib.request.urlopen(sys.argv[1] + "/metrics.json", timeout=10))
assert m["gauges"]["valkey_cache_enabled"] == 1, m["gauges"]
assert m["gauges"]["valkey_cache_healthy"] == 1, m["gauges"]
assert m["counters"]["valkey_cache_stores_total"] >= 1, m["counters"]
assert m["counters"]["valkey_cache_bytes_stored_total"] > 0, m["counters"]
PY
stop_server

start_server --prefix-cache-valkey "$VK_ENDPOINT" --prefix-cache-valkey-namespace "$NS"
CONTENT2=$(fire_long)
grep -q '\[valkey-cache\] restored' "$LOGFILE" || fail "no [valkey-cache] restored line after restart"
[ -n "$CONTENT1" ] && [ "$CONTENT1" = "$CONTENT2" ] || fail "output diverged"
python3 - "$BASE" <<'PY' || fail "metrics missing Valkey restore counters"
import json, sys, urllib.request
m = json.load(urllib.request.urlopen(sys.argv[1] + "/metrics.json", timeout=10))
assert m["counters"]["valkey_cache_hits_total"] >= 1, m["counters"]
assert m["counters"]["valkey_cache_tokens_restored_total"] > 0, m["counters"]
assert m["counters"]["valkey_cache_bytes_restored_total"] > 0, m["counters"]
prom = urllib.request.urlopen(sys.argv[1] + "/metrics", timeout=10).read().decode()
assert "mlx_serve:valkey_cache_hits_total 1" in prom, prom
PY
stop_server

echo "ALL PASS test_prefix_cache_valkey"
