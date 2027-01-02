#!/bin/bash
# Each short chat can use the full Hy4 window. Only its filled rows should stay resident between turns.
set -euo pipefail
cd "$(dirname "$0")/.."
source tests/_lib_models.sh
model=$(find_model beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw) || { echo "SKIP: no Hy4.1 STQ pack"; exit 0; }
model_fits "$model" || { echo "SKIP: Hy4.1 does not fit"; exit 0; }
mkdir -p "$HOME/claude-tmp"
PYTHONPATH=tests python3 -u - "$model" "${1:-11473}" <<'PY'
import json, os, re, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from lib.server import wait_health, stop

model, port = sys.argv[1:]
base = "http://127.0.0.1:" + port
def api(path, body=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.load(r)

with tempfile.TemporaryDirectory(dir=Path.home() / "claude-tmp") as home:
    p = subprocess.Popen([os.getenv("BINARY", "./zig-out/bin/mlx-serve"), "--serve", "--port", port,
                          "--model-dir", str(Path(model).parent), "--max-concurrent", "4", "--metrics",
                          "--ctx-size", "1048576", "--log-file", "off"], env=dict(os.environ, HOME=home))
    try:
        wait_health(base, 30, p)
        api("/v1/load-model", {"model": model})
        before = api("/props")["memory"]
        assert before["weights_bytes"] > 0, before
        replies = []
        for word in ("blue", "green", "red", "white", "blue"):
            msg = {"role": "user", "content": (word + " ") * 1024 + "Repeat the color once. No other text."}
            r = api("/v1/chat/completions", {"model": model, "messages": [msg], "temperature": 0, "enable_thinking": False})
            replies.append(r["choices"][0]["message"]["content"])
            print(word, r["usage"], replies[-1][:50])
        mem = api("/props")["memory"]
        log = (Path(home) / ".sushi/logs/sushi-engine.log").read_text()
        parks = [int(n) for n in re.findall(r"model parks (\d+) MB;", log)]
        print("Held MiB after each turn", parks, "reported memory", mem)
        assert len(parks) == 5 and 0 < max(parks) < 2048, parks
        assert "Concurrency: max_concurrent=4 " in log
        assert replies[0] and replies[-1] == replies[0] and r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
        assert mem["active_bytes"] > before["weights_bytes"] and mem["peak_bytes"] >= mem["active_bytes"]
        assert mem["peak_bytes"] < before["peak_bytes"] + (8 << 30), mem
        assert mem["kv_cache_bytes"] > 0 and mem["max_safe_context"] == 1048576
        resident = next(m["bytes_resident"] for m in api("/v1/models")["data"] if m["loaded"])
        assert resident > before["weights_bytes"] and api("/api/ps")["models"][0]["size_vram"] == resident
        sampled = api("/metrics.json")["gauges"]["live_sampled_ms"]
        deadline = time.monotonic() + 6
        while (g := api("/metrics.json")["gauges"])["live_sampled_ms"] == sampled or g["sushi_active_bytes"] != resident:
            assert time.monotonic() < deadline, (resident, g)
            time.sleep(0.1)
        print("Resident bytes", resident, "process MiB", g["memory_mb"])
        assert 0 < g["memory_mb"] < (before["weights_bytes"] >> 20) + 8192, g
        assert g["mlx_overbilled_bytes"] == 0, g

        # Cross the initial reply allocation in both solo and grouped verification.
        def count(start):
            prompt = f"Count in whole numbers from {start} to 4000, writing one number per line. No explanations, no omissions, no ellipses. Begin immediately."
            r = api("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": prompt}],
                                              "max_tokens": 1792, "temperature": 0, "enable_thinking": False})
            assert r["usage"]["completion_tokens"] == 1792 and r["choices"][0]["finish_reason"] == "length", r["usage"]
        count(1)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(count, (2, 3)))
    finally:
        stop(p)
PY
