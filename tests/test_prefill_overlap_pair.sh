#!/usr/bin/env bash
# Run from a third machine or one of the Macs. Both SSH targets need the same ReleaseFast build and Llama 3 pack.
set -euo pipefail
exec python3 - "$@" <<'PY'
import argparse, json, re, shlex, signal, statistics, subprocess, tempfile, time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

SSH = ["ssh", "-T", "-S", "none", "-oBatchMode=yes", "-oConnectTimeout=10", "-oExitOnForwardFailure=yes"]
SIZES = (2048, 8192)

def decoder(tok):
    # Reverse Llama 3's byte-level BPE for each individual logprob token. Re-encoding joined text can merge IDs.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    glyph = [None] * 256
    n = 256
    for b in range(256):
        glyph[b] = chr(b if b in visible else n)
        n += b not in visible
    vocab = tok["model"]["vocab"]
    added = {t["content"]: t["id"] for t in tok.get("added_tokens", [])}
    def token_id(t):
        if t in added:
            return added[t]
        if re.fullmatch(r"bytes:(?:\\x[0-9a-fA-F]{2})+", t):
            raw = bytes.fromhex(t[6:].replace("\\x", ""))
        else:
            raw = t.encode()
        return vocab["".join(glyph[b] for b in raw)]
    return token_id

def compare(off, on):
    a, b = off[0], on[0]
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            gaps = (off[1][i], on[1][i])
            detail = f"first difference at {i}, {x} vs {y}, top-2 margins {gaps}"
            if not all(0 <= g < 0.05 for g in gaps):
                raise ValueError(detail)
            return "near-tie, " + detail
    if not a or len(a) != len(b):
        raise ValueError(f"empty or truncated ID trace {a} vs {b}")
    return "identical"

def sample(log, size, on):
    rate = re.search(rf"<- {size}\+\d+ tokens .*?\[prefill: ([\d.]+) tok/s,", log)
    if not rate or ("llama prefill overlap engaged (rank=0 " in log) != bool(on):
        raise ValueError("missing uncached timing or wrong rank 0 overlap state")
    return float(rate[1])

def peak(host, log, limit):
    worker = max(map(int, re.findall(r"peak_bytes=(\d+)", log)), default=0)
    if min(host, worker) <= 0 or (limit and max(host, worker) > limit * 2**30):
        raise ValueError(f"missing or excessive MLX peak in bytes {host}, {worker}")
    return host, worker

def wait_for(log, marker, processes, offset=0):
    for _ in range(900):
        for p in processes:
            if p.poll() is not None:
                raise RuntimeError(f"SSH exited with {p.returncode}, see {log.parent}")
        text = log.read_bytes()[offset:].decode(errors="replace")
        if marker in text:
            return text
        time.sleep(.1)
    raise TimeoutError(marker)

def launch(procs, ssh, cmd, log):
    # EOF on this SSH session stops only its own child, including when a request fails.
    remote = shlex.join(cmd) + r''' </dev/null &
pid=$!
stop() {
    kill "$pid" 2>/dev/null || return 0
    for i in 1 2 3 4 5; do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
    kill -KILL "$pid" 2>/dev/null || :
}
trap stop EXIT
trap 'exit 1' HUP INT TERM
read -r _ || :
'''
    with log.open("wb") as out:
        procs.append(subprocess.Popen(ssh + ["sh -c " + shlex.quote(remote)], stdin=subprocess.PIPE,
                                      stdout=out, stderr=subprocess.STDOUT))

def run(a, root, on, token_id, prompts):
    name = "on" if on else "off"
    logs = [root / f"{name}-{r}.log" for r in range(2)]
    procs, traces = [], {}
    http = build_opener(ProxyHandler({}))
    def api(path, **body):
        data = json.dumps({"model": str(a.model), **body}).encode() if body else None
        req = Request(f"http://127.0.0.1:{a.port + 1}" + path, data, {"Content-Type": "application/json"})
        with http.open(req, timeout=180) as resp:
            return json.load(resp)

    prefix = ["env", f"MLX_SERVE_GPU_CEILING_MB={a.mlx_limit_gib * 1024}"]
    try:
        forward = f"127.0.0.1:{a.port + 1}:127.0.0.1:{a.port}"
        launch(procs, SSH + ["-L", forward, "--", a.host],
               prefix + [f"MLX_SERVE_TP_PREFILL_OVERLAP={on}", a.binary, "--serve", "--host", "127.0.0.1",
                         "--port", str(a.port), "--log-file", "off", "--model-dir", str(a.model.parent),
                         "--dist", "tensor", "--dist-model", str(a.model), "--dist-coordinator", a.coordinator,
                         "--dist-device", a.devices[0], "--warmup-full", "--ctx-size", "12288", "--kv-quant", "off",
                         "--prefix-cache-entries", "0", "--prefill-chunk", "2048"], logs[0])
        wait_for(logs[0], "joining as rank 0/2", procs)
        launch(procs, SSH + ["--", a.worker], prefix + [a.binary, "worker", "--coordinator", a.coordinator,
               "--device", a.devices[1], "--model-dir", str(a.worker_dir or a.model.parent)], logs[1])
        wait_for(logs[0], "1 workers joined", procs)
        api("/v1/load-model", model=str(a.model))
        wait_for(logs[0], "sharded across 2 Macs", procs)
        wait_for(logs[1], "worker rank 1 ready", procs)
        host_peak = 0
        for size in SIZES:
            rates = []
            for rep in range(4):
                key = (size, rep)
                if key not in prompts:
                    text = f"{size + rep} " + "The river flows past the mill and into the sea. " * 1024
                    prompts[key] = api("/tokenize", content=text)["tokens"][:size]
                    (root / f"{size}-{rep}.json").write_text(json.dumps(prompts[key]))
                start, worker_start = [log.stat().st_size for log in logs]
                resp = api("/v1/completions", prompt=prompts[key], temperature=0, repeat_penalty=1,
                           presence_penalty=0, frequency_penalty=0, max_tokens=16, logprobs=2, stream=False)
                (root / f"{name}-{size}-{rep}.json").write_text(json.dumps(resp))
                usage = resp["usage"]
                if usage["prompt_tokens"] != size or usage["prompt_tokens_details"]["cached_tokens"]:
                    raise ValueError(usage)
                # The response and stderr travel on different SSH channels.
                log = wait_for(logs[0], "tok/s, decode:", procs, start)
                rate = sample(log, size, on)
                worker = wait_for(logs[1], "peak_bytes=", procs, worker_start)
                if ("llama prefill overlap engaged (rank=1 " in worker) != bool(on):
                    raise ValueError("wrong rank 1 overlap state")
                props = api("/props")
                c = props["cluster"]
                if c["mode"] != "tensor" or c["size"] != 2 or not (c["joined"] and c["worker_ready"] and c["planned"]):
                    raise ValueError(c)
                host_peak = max(host_peak, props["memory"]["peak_bytes"])
                peaks = peak(host_peak, worker, a.mlx_limit_gib)
                if rep == 0:
                    continue
                lp = resp["choices"][0]["logprobs"]
                ids = [token_id(t) for t in lp["tokens"]]
                gaps = []
                for candidates in lp["top_logprobs"]:
                    x, y = sorted(candidates.values(), reverse=True)[:2]
                    gaps.append(x - y)
                if not ids or len(ids) != len(gaps):
                    raise ValueError("incomplete logprobs")
                traces[key] = (ids, gaps)
                rates.append(rate)
            print(f"{name} {size} prefill tok/s {rates}, median {statistics.median(rates)}", flush=True)
        print(f"{name} MLX peak GiB (rank 0, rank 1) {[round(x / 2**30, 3) for x in peaks]}")
        (root / f"{name}-ids.json").write_text(json.dumps({str(k): v for k, v in traces.items()}))
        return traces
    finally:
        for p in procs:
            p.stdin.close()
            try:
                p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

def main():
    parser = argparse.ArgumentParser(prog="test_prefill_overlap_pair.sh", description="Cold Llama 3 TP2 prefill over SSH")
    parser.add_argument("model", type=Path, help="absolute model directory on rank 0")
    parser.add_argument("host", help="rank 0 SSH target")
    parser.add_argument("worker", help="rank 1 SSH target")
    parser.add_argument("--coordinator", required=True, help="rank 0 Thunderbolt IPv4:port")
    parser.add_argument("--devices", nargs=2, required=True, metavar=("RDMA0", "RDMA1"))
    parser.add_argument("--worker-dir", type=Path, help="parent of the same pack on rank 1")
    parser.add_argument("--binary", default="mlx-serve", help="server binary on both targets")
    parser.add_argument("--port", type=int, default=18761, help="HTTP port on rank 0 (runner uses port + 1)")
    parser.add_argument("--mlx-limit-gib", type=int, default=0, help="admission ceiling and maximum measured MLX GiB per rank")
    a = parser.parse_args()
    if not a.model.is_absolute() or a.mlx_limit_gib < 0:
        parser.error("use an absolute model path and a nonnegative limit")
    root = Path(tempfile.mkdtemp(prefix="prefill-pair-"))
    print(f"Logs, prompts and traces in {root}", flush=True)
    vocab = subprocess.check_output(SSH + ["--", a.host, "cat " + shlex.quote(str(a.model / "tokenizer.json"))])
    token_id = decoder(json.loads(vocab))
    prompts = {}
    off, on = [run(a, root, arm, token_id, prompts) for arm in (0, 1)]
    for key in off:
        print(f"{key} greedy IDs {compare(off[key], on[key])}")

if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
PY
