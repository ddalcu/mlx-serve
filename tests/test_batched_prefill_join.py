#!/usr/bin/env python3
"""Seven cold prompts join a streaming Qwen4 on an M4 Max.

Use a warm, otherwise idle server with eight slots and the default decode share.
Use --log-level debug to check the split or a seventh arrival during preparation.

    python3 tests/test_batched_prefill_join.py 19513 --server-log server.log
    python3 tests/test_batched_prefill_join.py 19513 --server-log server.log --one-token
    python3 tests/test_batched_prefill_join.py 19513 --reference
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
from pathlib import Path
from threading import Barrier, Event
from time import perf_counter as now
import urllib.request
import uuid


def probe(args):
    ready = Event()
    gate = Barrier(7, timeout=30)
    offset = args.server_log.stat().st_size if args.server_log else 0
    limit = 1 if args.one_token else 64

    def stream(prompt, lead=False):
        body = dict(model=args.model, temperature=0, max_tokens=384 if lead else limit,
                    messages=[dict(role="user", content=prompt)], stream=True,
                    stream_options={"include_usage": True})
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        frames, usage = [], {}
        if not lead:
            gate.wait()
        start = now()
        with urllib.request.urlopen(req, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    break
                event = json.loads(raw)
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    if any(delta.get(key) for key in ("content", "reasoning_content", "reasoning")):
                        frames.append(now())
                        if lead and len(frames) == 4:
                            ready.set()
            else:
                raise AssertionError("stream ended without [DONE]")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        assert frames and usage["completion_tokens"] > 0, usage
        return dict(start=start, frames=frames, end=now(),
                    uncached=usage["prompt_tokens"] - cached, output=usage["completion_tokens"])

    def join(i):
        prompt = f"[{i}-{args.tag}] What is the largest reading in this table?\n"
        prompt += "\n".join(f"Reading {j}: {(j * 31 + i) % 102} units in station {(7 * i + j) % 13}."
                            for j in range(55))
        return stream(prompt)

    with ThreadPoolExecutor(max_workers=8) as pool:
        lead = pool.submit(stream, f"[{args.tag}-lead] Write an extensive report in 30 sections on railway "
                           "infrastructure. Provide concrete examples. Aim for 2500 words.", True)
        assert ready.wait(90), "lead did not start"
        jobs = [pool.submit(join, i) for i in range(7)]
        rows = sorted((job.result() for job in jobs), key=lambda r: r["frames"][0])
        original = lead.result()["frames"]

    first = rows[0]
    start = min(r["start"] for r in rows)
    last = rows[-1]["frames"][0]
    assert all(r["start"] < first["frames"][0] for r in rows), "requests did not overlap"
    assert original[3] < start < last < original[-1], "lead did not span the burst"
    second = rows[1]["frames"][0]
    delays = sorted(round(1000 * (r["frames"][0] - r["start"]), 1) for r in rows)

    def ms(t):
        return round(1000 * (t - start), 1)

    print(json.dumps(dict(tag=args.tag, uncached=[r["uncached"] for r in rows],
                          ttftMs=delays, firstDoneMs=ms(min(r["end"] for r in rows)),
                          leadMs=[ms(t) for t in original if start < t < last])), flush=True)
    if args.one_token:
        assert all(r["output"] == 1 for r in rows)
    if args.server_log:
        with args.server_log.open("rb") as log:
            log.seek(offset)
            split = check_trace(log.read(), args.one_token)
        if not split:
            assert any(start < t < first["frames"][0] for t in original), "no lead output during joint prefill"
            return
    if args.one_token:
        assert first["end"] < second, "first one-token response waited for the full prefill"
        assert any(start < t < second for t in original), "no lead output before the second group"
    else:
        assert any(first["frames"][0] < t < second for t in original), "no lead output between the two groups"


def check_trace(trace, one_token):
    _, split, rest = trace.partition(b"[batched-prefill] late arrivals (rows=7 ")
    if split:
        count = 6
    else:
        _, joined, rest = trace.partition(b"[batched-prefill] seventh arrival during preparation")
        assert joined, "no late burst"
        count = 7
    burst, group, _ = rest.partition(f"[batched-prefill] engaged (rows={count} ".encode())
    assert group, f"missing {count}-row prefill"
    early = one_token and bool(split)
    tick = (b"[batched-prefill] one-token tick before group" if early else
            f"[batched-prefill] interleaved decode (rows={count})".encode())
    at = burst.find(tick)
    assert at >= 0, "missing decode tick"
    calls = re.finditer(rb"\[moe\] SIMD prefill \(tokens=(\d+)\)", burst)
    joint = next((m.start() for m in calls if int(m[1]) > 2048), None)
    assert joint is not None, "missing joint SIMD projection"
    assert (at < joint) == early, "decode tick on the wrong side of the first joint projection"
    return bool(split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--model", default="Qwen4-35B-A3B-oQ4e-mtp")
    parser.add_argument("--tag", default=uuid.uuid4().hex)
    log = parser.add_mutually_exclusive_group(required=True)
    log.add_argument("--server-log", type=Path, help="check engagement in this batch's debug log")
    log.add_argument("--reference", action="store_true", help="check only the HTTP behavior")
    parser.add_argument("--one-token", action="store_true", help="require early completion when a row splits off")
    probe(parser.parse_args())
