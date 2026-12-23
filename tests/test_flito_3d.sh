#!/usr/bin/env bash
# FLiTo image-to-3D smoke test on the main server:
#   headless boot -> load pack by absolute path -> /v1/models shows "3d" capability ->
#   /v1/3d/generations (discs, splat, mesh, stream:true) -> invalid-param 400s -> unload.
#
# Skips gracefully when no FLiTo pack is present.
# Usage: FLITO_MODEL=<pack dir> ./tests/test_flito_3d.sh [port]
set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11437}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/zig-out/bin/mlx-serve"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }

PACK="${FLITO_MODEL:-$(ls -d ~/.mlx-serve/models/local/FLiTo* ~/.mlx-serve/models/*/FLiTo* 2>/dev/null | head -1)}"
[ -n "$PACK" ] || { echo "SKIP: no FLiTo pack (set FLITO_MODEL to its directory)"; exit 0; }
[ -f "$PACK/gs_decoder.safetensors" ] || { echo "SKIP: $PACK is not a complete FLiTo pack"; exit 0; }

WORK="$(mktemp -d)"
LOG="$WORK/server.log"
mkdir -p "$WORK/home" "$WORK/empty"
HOME="$WORK/home" "$BIN" --serve --model-dir "$WORK/empty" --port "$PORT" >"$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; rm -rf "$WORK"' EXIT
srv_wait_health "http://127.0.0.1:$PORT" 60 1 "$SRV" || kill -0 "$SRV" 2>/dev/null || { echo "FAIL: server did not start"; tail -10 "$LOG"; exit 1; }

api() { curl -s -m 600 "http://127.0.0.1:$PORT$1" "${@:2}"; }
ID="$(basename "$PACK")"

# 1. Load by absolute path -> ready with "3d" capability.
api /v1/load-model -X POST -H 'Content-Type: application/json' -d "{\"model\":\"$PACK\"}" >/dev/null
api /v1/models | python3 -c "
import sys, json
d = json.load(sys.stdin)['data']
m = [x for x in d if x['id'] == '$ID' and x['state'] == 'ready' and '3d' in x.get('capabilities', [])]
assert m, 'FLiTo not ready with 3d cap: ' + json.dumps(d)
assert m[0]['meta']['architecture'] == 'flito', m[0]['meta']
print('PASS: load-model by path -> FLiTo ready, capabilities', m[0]['capabilities'])
" || { echo "FAIL: ready 3D model missing '3d' capability"; tail -20 "$LOG"; exit 1; }

# 2. Generate synthetic RGBA cutout PNG + request payloads.
python3 - "$WORK" "$ID" <<'PY'
import base64, json, struct, sys, zlib
work, mid = sys.argv[1], sys.argv[2]
W = H = 256
rows = b""
for y in range(H):
    row = bytearray([0])
    for x in range(W):
        inside = ((x - 128) / 72) ** 2 + ((y - 128) / 88) ** 2 < 1
        row += bytes([190, 90, 55, 255] if inside else [0, 0, 0, 0])
    rows += bytes(row)
def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
png = (b"\x89PNG\r\n\x1a\n"
       + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 6, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(rows))
       + chunk(b"IEND", b""))
b64 = base64.b64encode(png).decode()
base = {"model": mid, "image": b64, "seed": 42}
def dump(name, body): json.dump(body, open(f"{work}/{name}.json", "w"))
dump("discs", dict(base, stream=True))
dump("splat", dict(base, geometry="splat", stream=True))
dump("mesh", dict(base, geometry="mesh", stream=True))
dump("bad_geometry", dict(base, geometry="voxel"))
dump("bad_steps", dict(base, steps=0))
dump("unknown_field", dict(base, bogus_param=123))
PY

check_glb() {  # <sse file> <label> <expected check>
  python3 - "$1" "$2" "$3" <<'PY'
import base64, json, struct, sys
ev = [json.loads(l[5:]) for l in open(sys.argv[1]).read().splitlines() if l.startswith("data:")]
prog = [e for e in ev if e.get("type") == "progress"]
comp = [e for e in ev if e.get("type") == "complete"]
assert comp, f"{sys.argv[2]}: missing complete event, got {ev[-3:]}"
r = comp[0]
assert r.get("format") == "glb", f"format={r.get('format')}"
b = base64.b64decode(r["data"])
magic, version, total = struct.unpack("<III", b[:12])
assert magic == 0x46546C67 and version == 2 and total == len(b), (hex(magic), version, total, len(b))
jlen, jtype = struct.unpack("<II", b[12:20])
assert jtype == 0x4E4F534A
g = json.loads(b[20:20 + jlen])
blen, btype = struct.unpack("<II", b[20 + jlen:28 + jlen])
assert btype == 0x004E4942
bin_data = b[28 + jlen:28 + jlen + blen]
prims = g["meshes"][0]["primitives"][0]
pos_acc = g["accessors"][prims["attributes"]["POSITION"]]
pmin, pmax = pos_acc["min"], pos_acc["max"]
import math
for v in pmin + pmax:
    assert math.isfinite(v) and abs(v) < 3.0, f"bad POSITION bound: {pmin} .. {pmax}"
kind = sys.argv[3]
if kind == "splat":
    assert "KHR_gaussian_splatting" in g.get("extensionsUsed", []), g.get("extensionsUsed")
elif kind == "mesh":
    assert "COLOR_0" in prims["attributes"], prims["attributes"]
else:
    assert len(g.get("meshes", [])) >= 1
print(f"PASS: {sys.argv[2]} -> valid GLB ({len(b)} bytes, {pos_acc['count']} verts, bounds {[round(x,3) for x in pmin]}..{[round(x,3) for x in pmax]}, {len(prog)} progress events)")
PY
}

for mode in discs splat mesh; do
  t0=$(python3 -c 'import time; print(time.time())')
  api /v1/3d/generations -X POST -H 'Content-Type: application/json' -d @"$WORK/$mode.json" >"$WORK/$mode.sse"
  dt=$(python3 -c "import time; print(f'{time.time()-${t0}:.2f}s')")
  if [ "$mode" = "mesh" ] && grep -q "mesh_decoder" "$WORK/$mode.sse"; then
    echo "SKIP: mesh (no mesh_decoder.safetensors in pack)"
    continue
  fi
  check_glb "$WORK/$mode.sse" "$mode ($dt)" "$mode" || { head -20 "$WORK/$mode.sse"; exit 1; }
done

# 3. Invalid params must return HTTP 400 naming the bad field.
for bad in bad_geometry bad_steps unknown_field; do
  code=$(curl -s -o "$WORK/$bad.out" -w "%{http_code}" -m 30 -X POST -H 'Content-Type: application/json' \
    -d @"$WORK/$bad.json" "http://127.0.0.1:$PORT/v1/3d/generations")
  if [ "$code" != "400" ]; then
    echo "FAIL: $bad expected 400, got $code: $(cat "$WORK/$bad.out")"
    exit 1
  fi
  if [ "$bad" = "unknown_field" ] && ! grep -q "bogus_param" "$WORK/$bad.out"; then
    echo "FAIL: unknown_field 400 did not name 'bogus_param': $(cat "$WORK/$bad.out")"
    exit 1
  fi
  echo "PASS: $bad -> HTTP 400"
done

echo "ALL FLiTo 3D HTTP smoke tests PASSED"
