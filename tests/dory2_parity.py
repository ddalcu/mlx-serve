"""Serve a local NetProjects 8-bit pack with the freshly built native plugin."""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
BINARY = HERE.parent / "zig-out/bin/mlx-serve"
# Greedy MLX-LM reference, NetProjects cf2d5f19. The first two scores are
# compared as a difference so normalization and token suppression cancel out.
FRANCE = [1784, 8961, 1307, 5498, 1395]
PRIMES = [1784, 2158, 6184, 8156, 8091, 1584]
MARGINS = {1: 4.75, 2: 3.125, 3: 3.1875, 4: 3.125}


def check(base, loops):
    def request(path, **body):
        data = json.dumps(body).encode() if body else None
        req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.load(response)

    model = request("/v1/models")["data"][0]
    assert model["meta"]["engine"] == "mlx", model
    assert model["meta"]["num_layers"] == 28 + 24 * loops, model
    options = dict(model=model["id"], temperature=0, max_tokens=12)
    result = request("/v1/completions", prompt=FRANCE, logprobs=5, **options)["choices"][0]
    expected = ' Paris." -> "The capital of France is Paris." (' if loops == 1 else ' Paris." -> "What is the capital of France?" ('
    assert result["text"] == expected, (loops, result["text"])
    scores = sorted(result["logprobs"]["top_logprobs"][0].values(), reverse=True)
    assert abs(scores[0] - scores[1] - MARGINS[loops]) < 0.15, (loops, scores)
    print(f"{loops} passes: 12 reference tokens and first-token score gap matched", flush=True)
    if loops != 2:
        return
    primes = request("/v1/completions", prompt=PRIMES, **options)
    assert primes["choices"][0]["text"] == " 2, 3, 5, 7,", primes
    # Compare the 32-row head tile against a full prompt projection, on
    # the same final row. Echo with logprobs must keep all prompt scores.
    # Keep this prompt independent of both cached completions above.
    prompt = [1] + PRIMES * 12 + FRANCE
    params = dict(prompt=prompt, logprobs=5, **options)
    tail = request("/v1/completions", **params)["choices"][0]["logprobs"]
    full = request("/v1/completions", echo=True, **params)["choices"][0]["logprobs"]
    assert len(full["tokens"]) == len(prompt) + len(tail["tokens"])
    for key in ("tokens", "token_logprobs", "top_logprobs"):
        assert full[key][len(prompt):] == tail[key], key
    print("Last-row prompt scores matched full echo", flush=True)
    # Cross the hybrid cache checkpoint boundary and force a chunked prefill.
    msg = "The reference string is ORBIT. " + "This is filler. " * 76
    msg += "What is the reference string? Reply with the exact string only."
    chat = dict(messages=[dict(role="user", content=msg)], enable_thinking=False, **options)
    cold = request("/v1/chat/completions", **chat)
    warm = request("/v1/chat/completions", **chat)
    cached = warm["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= 256, warm["usage"]
    for reply in (cold, warm):
        assert reply["choices"][0]["message"]["content"].strip() == "ORBIT", reply
    print(f"Second reference and chat matched, restored {cached} prompt tokens", flush=True)

    # Repeated source code supplies long drafts. Every renamed table
    # interrupts one, so generation must continue from the kept state.
    code = "\n\n".join(
        f'def get_{name}(db, record_id):\n'
        f'    row = db.execute("select {name} from users where id = ?", [record_id]).fetchone()\n'
        '    return row[0] if row else None'
        for name in ("email", "name", "city", "state", "country", "street",
                     "phone", "zip", "age", "last_login", "shipping_code")
    )
    edit = ("<|im_start|>user\nEdit this Python file. Rename the table users to customers "
            "throughout. Return the complete file without any explanation.\n\n" + code
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>")

    def stream(lookup):
        body = dict(model=model["id"], prompt=edit, temperature=0, max_tokens=128,
                    stream=True, enable_pld=lookup, enable_mtp=False, enable_drafter=False)
        req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        parts = []
        with urllib.request.urlopen(req, timeout=60) as res:
            for line in res:
                if not line.startswith(b"data: ") or b"[DONE]" in line:
                    continue
                for choice in json.loads(line[6:])["choices"]:
                    parts.append(choice.get("text", ""))
        return "".join(parts)

    serial = stream(False)
    assert serial.count("from customers") >= 2, serial
    assert stream(True) == serial, "Prompt lookup diverged after a partial acceptance"
    print("Prompt lookup and serial Python edits matched", flush=True)


def serve(home, pack, loops):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = [str(BINARY), "--no-plugins", "--model", str(pack), "--serve", "--host", "127.0.0.1",
           "--port", str(port), "--ctx-size", "4096", "--prefill-chunk", "128",
           "--no-warmup-eager", "--log-level", "info", "--pld", "--pld-draft-len", "7", "--pld-key-len", "3", "--log-file", "off"]
    env = dict(os.environ, HOME=str(home))
    settings = home / ".mlx-serve/model-settings.json"
    overrides = {} if loops == 2 else {str(pack): {"config_overrides": {"n_recurrent_loops": loops}}}
    settings.write_text(json.dumps(overrides))
    log = home / "server.log"
    with log.open("w") as output, subprocess.Popen(cmd, env=env, stdout=output, stderr=output) as proc:
        try:
            deadline = time.monotonic() + 90
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(base + "/health", timeout=2):
                        break
                except (OSError, TimeoutError):
                    time.sleep(0.25)
            else:
                raise RuntimeError(log.read_text()[-1500:])
            check(base, loops)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    if loops == 2:
        rounds = re.findall(r"\[spec-stats\] mode=pld attempts=(\d+) accepts=(\d+)", log.read_text())
        assert rounds and all(int(n) > 0 for n in rounds[-1]), rounds
        print("Prompt lookup attempted and accepted drafts", rounds[-1])


if __name__ == "__main__":
    pack = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        (home / ".mlx-serve").mkdir()
        for count in (2, 1, 3, 4):
            serve(home, pack, count)
