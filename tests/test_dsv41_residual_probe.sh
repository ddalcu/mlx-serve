#!/bin/bash
# Integration test for scripts/dsv41_residual_probe.py self-tests and fit -> eval round-trip.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}
if ! "$PY" -c "import numpy" 2>/dev/null; then
    echo "SKIP: numpy not installed in $PY"
    exit 0
fi

"$PY" "$ROOT/scripts/dsv41_residual_probe.py" --selftest

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

"$PY" - "$TMP" "$ROOT/scripts/dsv41_residual_probe.py" <<'PY'
import json, os, subprocess, sys, numpy as np
tmp, script = sys.argv[1], sys.argv[2]
cfg = '{"model_type":"deepseek_v41","num_hidden_layers":2,"hidden_size":4}'
open(os.path.join(tmp, "config.json"), "w").write(cfg)
taps = os.path.join(tmp, "taps")
os.makedirs(taps)
labels = []
for i in range(8):
    correct = (i % 2 == 0)
    sig = 2.0 if correct else -2.0
    arr = np.array([[[0.1, 0.0, 0.0, 0.0]], [[0.0, 0.1, 0.0, 0.0]], [[sig, 0.2, -0.1, 0.0]]], dtype=np.float32)
    np.save(os.path.join(taps, f"tap-{i:04d}.npy"), arr)
    open(os.path.join(taps, f"tap-{i:04d}.json"), "w").write(json.dumps({
        "file": f"tap-{i:04d}.npy", "phase": "decode", "position": 1,
        "prompt_tokens": 2, "rows": 1, "site_ranges": [[0, 3]], "tail_ids": [1],
    }) + "\n")
    labels.append(json.dumps({"id": f"tap-{i:04d}", "correct": correct, "response_len": 20 + i}))
labels_path = os.path.join(tmp, "labels.jsonl")
open(labels_path, "w").write("\n".join(labels) + "\n")
out = os.path.join(tmp, "probe.json")
subprocess.run([sys.executable, script, "fit", "--tap-dir", taps, "--labels", labels_path,
                "--config", os.path.join(tmp, "config.json"), "--layers", "2", "--folds", "2", "--out", out], check=True)
probe = json.load(open(out))
assert probe["version"] == 1 and probe["layers"] == [2] and probe["hidden_size"] == 4
assert probe["metrics"]["cv_roc_auc"] == 1.0
subprocess.run([sys.executable, script, "eval", "--probe", out, "--tap-dir", taps, "--labels", labels_path], check=True)
PY
echo "PASS: test_dsv41_residual_probe.sh"
