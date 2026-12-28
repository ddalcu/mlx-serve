#!/usr/bin/env python3
"""On a fresh Qwen4 server, fail the first grouped chunk while another stream decodes.

Start with MLX_SERVE_DIAG=mlx-fault-chunk=4 --no-warmup-eager --no-mtp.
The lead uses three prefill checkpoints before the seven requests join.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier, Event
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def probe(port, model, server_log):
    ready = Event()
    refused = Event()
    gate = Barrier(7, timeout=30)
    offset = server_log.stat().st_size

    def send(tag, stream=False):
        prompt = f"[{tag}] Write a long article about each of these cities.\n"
        prompt += "\n".join(f"City {i} was founded in {1800 + i} on a river." for i in range(32))
        body = dict(model=model, temperature=0, stream=stream, max_tokens=384 if stream else 8,
                    messages=[dict(role="user", content=prompt)])
        request = Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        return urlopen(request, timeout=180)

    def lead():
        count = 0
        resumed = False
        with send("lead", True) as r:
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    return resumed
                chunk = json.loads(payload)
                assert "error" not in chunk, chunk
                for choice in chunk.get("choices", []):
                    assert choice.get("finish_reason") != "error", choice
                    if any(choice.get("delta", {}).get(k) for k in ("content", "reasoning_content", "reasoning")):
                        resumed = resumed or refused.is_set()
                        count += 1
                        if count == 4:
                            ready.set()
        raise AssertionError("lead closed before [DONE]")

    def join(index):
        gate.wait()
        try:
            with send(index) as r:
                assert json.load(r)["usage"]["completion_tokens"] > 0
                return r.status
        except HTTPError as exc:
            msg = exc.read().decode()
            assert exc.code == 503 and "memory" in msg.lower(), (exc.code, msg)
            refused.set()
            return exc.code

    with ThreadPoolExecutor(max_workers=8) as pool:
        active = pool.submit(lead)
        assert ready.wait(90), "lead did not start"
        results = list(pool.map(join, range(7)))
        assert active.result(), "no lead output after the first 503"
    with server_log.open("rb") as log:
        log.seek(offset)
        assert b"injected by mlx-fault-chunk" in log.read()
    assert results.count(503) >= 3, results
    with send("after") as r:
        assert json.load(r)["usage"]["completion_tokens"] > 0
    print(results, "lead and follow-up succeeded")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("port", type=int)
    p.add_argument("--model", default="Qwen4-35B-A3B-oQ4e-mtp")
    p.add_argument("--server-log", type=Path, required=True)
    args = p.parse_args()
    probe(args.port, args.model, args.server_log)
