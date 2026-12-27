#!/bin/bash
# Test the built-in Dory plugin with a local 8-bit or BF16 pack. DORY2_MODEL selects one explicitly.
set -euo pipefail
cd "$(dirname "$0")/.."
source tests/_lib_models.sh
pack="${DORY2_MODEL:-$(find_fitting_model netprojects/Nemotron-Labs-Dory2.0-4B-MLX-8bit nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 || true)}"
if [[ -z "$pack" ]] || ! model_fits "$pack"; then
    echo "SKIP: Dory 2.0 4B pack missing or does not fit"
    exit 0
fi

PYTHONPATH=tests exec python3 -B - "$pack" <<'PY'
import json, os, socket, subprocess, sys, tempfile, urllib.request
from pathlib import Path
from lib.server import stop, wait_health

pack = Path(sys.argv[1]).resolve(strict=True)
quantized = bool(json.loads((pack / "config.json").read_text()).get("quantization"))
default = 2 if quantized else 4

def request(path, **body):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(base + "/v1/" + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as res:
        return json.load(res)

for loops in ([2, 1, 3, 4] if quantized else [4]):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = ["zig-out/bin/mlx-serve", "--model", str(pack), "--no-plugins", "--port", str(port),
           "--host", "127.0.0.1", "--ctx-size", "4096", "--prefill-chunk", "128",
           "--no-warmup-eager", "--log-file", "off"]
    if loops != default:
        cmd += ["--config-overrides", json.dumps({"n_recurrent_loops": loops})]
    with tempfile.TemporaryDirectory() as home:
        proc = subprocess.Popen(cmd, env=dict(os.environ, HOME=home))
        try:
            wait_health(base, 120, proc)
            model = request("models")["data"][0]
            assert model["meta"]["engine"] == "mlx" and model["meta"]["num_layers"] == 28 + 24 * loops, model
            opts = dict(model=model["id"], temperature=0, max_tokens=12)
            reply = request("completions", prompt=[1784, 8961, 1307, 5498, 1395], logprobs=5, **opts)["choices"][0]
            assert reply["text"].startswith(" Paris"), reply
            if quantized:
                # MLX-LM reference. Score differences cancel the log-softmax normalizer.
                expected = "The capital of France is Paris." if loops == 1 else "What is the capital of France?"
                assert reply["text"] == f' Paris." -> "{expected}" (', reply
                scores = sorted(reply["logprobs"]["top_logprobs"][0].values(), reverse=True)
                assert abs(scores[0] - scores[1] - [4.75, 3.125, 3.1875, 3.125][loops-1]) < 0.15, scores
            if loops == default:
                msg = "The reference string is ORBIT. " + "This is filler. " * 76
                msg += "What is the reference string? Reply with the exact string only."
                for _ in range(2):
                    chat = request("chat/completions", messages=[dict(role="user", content=msg)], enable_thinking=False, **opts)
                    assert chat["choices"][0]["message"]["content"].strip() == "ORBIT", chat
                assert chat["usage"]["prompt_tokens_details"]["cached_tokens"] >= 256, chat["usage"]
            print(f"PASS: Dory {loops} passes", flush=True)
        finally:
            stop(proc)
PY
