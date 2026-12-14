#!/usr/bin/env bash
# Direct3D-V3 mesh refine on the ONE main server: headless boot -> load the pack by absolute path -> /v1/models shows
# the "3d" capability -> POST /v1/3d/generations with a cutout + a mesh GLB -> a valid GLB at 512 (few steps: a
# smoke, not quality) -> named 400s -> streaming progress -> unload.
#
# Skips when no pack is present. A pack is wushuang98/Direct3D-V3-1.1's layout with dinov3/ inside
# (scripts/convert_direct3d_weights.py).
#
# Usage: DIRECT3D_MODEL=<pack dir> ./tests/test_direct3d_3d.sh [port]
set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11434}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/zig-out/bin/mlx-serve"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }

PACK="${DIRECT3D_MODEL:-$(ls -d ~/.mlx-serve/models/*/Direct3D-V3* 2>/dev/null | head -1)}"
[ -n "$PACK" ] || { echo "SKIP: no Direct3D-V3 pack (set DIRECT3D_MODEL to its directory)"; exit 0; }
[ -f "$PACK/model_index.json" ] && [ -d "$PACK/dinov3" ] || { echo "SKIP: $PACK has no model_index.json or dinov3/"; exit 0; }

WORK="$(mktemp -d)"
LOG="$WORK/server.log"
mkdir -p "$WORK/home" "$WORK/empty"
HOME="$WORK/home" "$BIN" --serve --model-dir "$WORK/empty" --port "$PORT" >"$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; rm -rf "$WORK"' EXIT
srv_wait_health "http://127.0.0.1:$PORT" 60 1 "$SRV" || kill -0 "$SRV" 2>/dev/null || { echo "FAIL: headless server did not start"; tail -5 "$LOG"; exit 1; }

api() { curl -s -m 3600 "http://127.0.0.1:$PORT$1" "${@:2}"; }
ID="$(basename "$PACK")"

# 1. Load by absolute path -> ready with the "3d" capability.
api /v1/load-model -X POST -H 'Content-Type: application/json' -d "{\"model\":\"$PACK\"}" >/dev/null
api /v1/models | python3 -c "
import sys,json
d=json.load(sys.stdin)['data']
m=[x for x in d if x['id']=='$ID' and x['state']=='ready' and '3d' in x.get('capabilities',[])]
assert m, 'Direct3D-V3 not ready with 3d cap: '+json.dumps(d)
print('PASS: load-model by path -> Direct3D-V3 ready, capabilities', m[0]['capabilities'])
" || { echo "FAIL: ready 3D model missing '3d' capability"; exit 1; }

# 2. A red disc cutout and a sphere GLB of it (y up, the frame the model was trained in).
python3 - "$WORK" "$ID" <<'PY'
import base64, json, math, struct, sys, zlib
work, mid = sys.argv[1], sys.argv[2]
W = H = 256
rows = b""
for y in range(H):
    row = bytearray([0])
    for x in range(W):
        d2 = (x - W // 2) ** 2 + (y - H // 2) ** 2
        row += bytes([200, 40, 40, 255]) if d2 < (W // 3) ** 2 else bytes([0, 0, 0, 0])
    rows += bytes(row)
def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 6, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
R, S = 16, 32
pos, idx = [], []
for i in range(R + 1):
    t = math.pi * i / R
    for j in range(S):
        p = 2 * math.pi * j / S
        pos += [0.5 * math.sin(t) * math.cos(p), 0.5 * math.cos(t), 0.5 * math.sin(t) * math.sin(p)]
for i in range(R):
    for j in range(S):
        a, b = i * S + j, i * S + (j + 1) % S
        idx += [a, b, a + S, b, b + S, a + S]
vb, ib = struct.pack(f"<{len(pos)}f", *pos), struct.pack(f"<{len(idx)}I", *idx)
g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
     "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
     "buffers": [{"byteLength": len(vb) + len(ib)}],
     "bufferViews": [{"buffer": 0, "byteLength": len(vb)}, {"buffer": 0, "byteOffset": len(vb), "byteLength": len(ib)}],
     "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos) // 3, "type": "VEC3",
                    "min": [-0.5] * 3, "max": [0.5] * 3},
                   {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"}]}
js = json.dumps(g).encode()
js += b" " * (-len(js) % 4)
bin_ = vb + ib
glb = struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(bin_)) + struct.pack("<II", len(js), 0x4E4F534A) + js \
    + struct.pack("<II", len(bin_), 0x004E4942) + bin_
base = {"model": mid, "image": base64.b64encode(png).decode(), "mesh": base64.b64encode(glb).decode(),
        "resolution": 512, "steps": 4, "seed": 7, "decimation_target": 20000}
json.dump(base, open(work + "/req.json", "w"))
json.dump(dict(base, stream=True), open(work + "/stream_req.json", "w"))
json.dump(dict(base, resolution=768), open(work + "/bad_res.json", "w"))
json.dump(dict(base, steps=0), open(work + "/bad_steps.json", "w"))
json.dump(dict(base, mesh=base64.b64encode(b"not a glb").decode()), open(work + "/bad_mesh.json", "w"))
json.dump({k: v for k, v in base.items() if k != "mesh"}, open(work + "/no_mesh.json", "w"))
PY

# 3. Refine -> a valid GLB.
code=$(api /v1/3d/generations -X POST -H 'Content-Type: application/json' \
  -d @"$WORK/req.json" -o "$WORK/resp.json" -w "%{http_code}")
[ "$code" = "200" ] || { echo "FAIL: refine http $code"; head -c 300 "$WORK/resp.json"; tail -5 "$LOG"; exit 1; }
python3 - "$WORK/resp.json" <<'PY'
import sys, json, base64, struct
r = json.load(open(sys.argv[1]))
assert r.get("format") == "glb", f"format={r.get('format')}"
b = base64.b64decode(r["data"])
magic, version, total = struct.unpack("<III", b[:12])
assert magic == 0x46546C67 and version == 2 and total == len(b), (hex(magic), version, total, len(b))
jlen, jtype = struct.unpack("<II", b[12:20])
assert jtype == 0x4E4F534A
g = json.loads(b[20:20 + jlen])
pos = g["accessors"][g["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
assert pos["count"] > 0, "empty mesh"
assert all(abs(c) < 0.75 for c in pos["min"] + pos["max"]), ("refined mesh left the input's frame", pos["min"], pos["max"])
print(f"PASS: /v1/3d/generations refine -> {len(b)} byte GLB, {pos['count']} vertices in the input's frame")
PY
[ $? -eq 0 ] || { echo "FAIL: GLB validity"; exit 1; }

# 4. Bad fields are 400s that name the field.
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "FAIL: server died after the refine"; exit 1; }
for f in bad_res:resolution bad_steps:steps bad_mesh:GLB no_mesh:mesh; do
  code=$(api /v1/3d/generations -X POST -H 'Content-Type: application/json' \
    -d @"$WORK/${f%%:*}.json" -o "$WORK/err.json" -w "%{http_code}")
  [ "$code" = "400" ] && grep -q "${f##*:}" "$WORK/err.json" || { echo "FAIL: ${f##*:} not a named 400 ($code)"; cat "$WORK/err.json"; exit 1; }
done
echo "PASS: bad resolution / steps / a non-GLB mesh / a missing mesh -> named 400s"

# 5. Streaming: stage progress + a complete event carrying the GLB.
code=$(api /v1/3d/generations -X POST -H 'Content-Type: application/json' \
  -d @"$WORK/stream_req.json" -o "$WORK/stream.txt" -w "%{http_code}")
[ "$code" = "200" ] || { echo "FAIL: stream refine http $code"; exit 1; }
grep -q 'direct3d-512' "$WORK/stream.txt" || { echo "FAIL: no direct3d stage progress in the stream"; exit 1; }
grep -q '"type":"complete"' "$WORK/stream.txt" || { echo "FAIL: no complete event in stream"; exit 1; }
echo "PASS: streaming -> stage progress + SSE complete event"

# 6. Unload.
api /v1/unload-model -X POST -H 'Content-Type: application/json' -d "{\"model\":\"$ID\"}" >/dev/null
api /v1/models | python3 -c "
import sys,json
d=json.load(sys.stdin)['data']
m=[x for x in d if x['id']=='$ID']
assert m and m[0]['state']=='unloaded', 'Direct3D-V3 should be unloaded: '+json.dumps(d)
print('PASS: unload-model -> Direct3D-V3 unloaded')
"
