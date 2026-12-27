#!/usr/bin/env python3
"""Seven cold prompts join a streaming Qwen4 on an M4 with the default decode share.

Run against an already warm server with eight slots. Count text and reasoning deltas only.
The first newcomer must start before the halfway point, with the original stream still moving.

    python3 tests/test_batched_prefill_join.py 19513 --server-log server.log
    python3 tests/test_batched_prefill_join.py 19513 --server-log server.log --one-token
    python3 tests/test_batched_prefill_join.py 19513 --server-log server.log --model GEMMA4 --spec-stop
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import Barrier, Event
from time import perf_counter as now
import urllib.request
import uuid


def probe(port, model, tag, server_log, spec_stop=False, one_token=False):
    ready = Event()
    gate = Barrier(8, timeout=30)
    offset = server_log.stat().st_size if server_log else 0
    limit = 1 if one_token else 64

    def stream(prompt, lead=False):
        body = dict(model=model, temperature=0, max_tokens=384 if lead else limit,
                    messages=[dict(role="user", content=prompt)], stream=True,
                    stream_options={"include_usage": True})
        if spec_stop:
            body.update(top_p=0.95, top_k=64, chat_template_kwargs={"enable_thinking": False})
            if lead:
                body["enable_pld"] = False
        data = json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data,
                                     {"Content-Type": "application/json"})
        frames, usage, text = [], {}, []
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
                    if spec_stop and not lead:
                        text.append(delta.get("content") or "")
                    if any(delta.get(key) for key in ("content", "reasoning_content", "reasoning")):
                        frames.append(now())
                        if lead and len(frames) == 4:
                            ready.set()
            else:
                raise AssertionError("stream ended without [DONE]")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        assert frames and usage["completion_tokens"] > 0 and cached <= 30, usage
        return dict(start=start, frames=frames, end=now(), cached=cached, tokens=usage["prompt_tokens"],
                    output=usage["completion_tokens"], body=hashlib.sha256(data).hexdigest(), text="".join(text))

    def join(i):
        if spec_stop:
            values = [3 * j for j in range(1, 6 + i % 3)]
            return stream(f"[{tag}-facts-{i}] What integer is returned by Python len({values})? Output the integer only.")
        prompt = f"[{i}-{tag}] What is the largest reading in this table?\n"
        prompt += "\n".join(f"Reading {j}: {(j * 31 + i) % 102} units in station {(7 * i + j) % 13}." for j in range(55))
        return stream(prompt)

    with ThreadPoolExecutor(max_workers=8) as pool:
        lead = pool.submit(stream, f"[{tag}-lead] Write an extensive report in 30 sections on railway infrastructure. "
                           "Provide concrete examples. Aim for 2500 words.", True)
        assert ready.wait(90), "lead did not start"
        jobs = [pool.submit(join, i) for i in range(7)]
        gate.wait()
        rows = [job.result() for job in jobs]
        old = lead.result()

    start = min(r["start"] for r in rows)
    first = min(r["frames"][0] for r in rows)
    last = max(r["frames"][0] for r in rows)
    assert all(r["start"] < first for r in rows)
    assert old["frames"][3] < start < last < old["frames"][-1]
    if server_log:
        with server_log.open("rb") as log:
            log.seek(offset)
            marker = b"pld=disabled (company:" if spec_stop else b"[batched-prefill] late arrivals"
            assert marker in log.read(), f"no {marker!r} during this batch"
    if spec_stop:
        print(json.dumps(dict(tag=tag, lead=old, joiners=rows)), flush=True)
        for i, row in enumerate(rows):
            assert row["text"].strip() == str(5 + i % 3) and row["output"] == 1, row
        return
    assert all(700 <= r["tokens"] <= 1024 for r in rows)
    progress = [t for t in old["frames"] if start < t < last]
    bounds = [start, *progress, last]
    gaps = [b - a for a, b in zip(bounds, bounds[1:])]
    central = sum(start + (last - start) / 4 < t < last - (last - start) / 4 for t in progress)
    first_done_ms = (min(r["end"] for r in rows) - start) * 1000
    print(json.dumps(dict(port=port, tag=tag, lead=old, joiners=rows, central=central,
                          firstDoneMs=round(first_done_ms, 2),
                          ttftMs=[round((r["frames"][0] - r["start"]) * 1000, 2) for r in rows],
                          maxGapMs=round(max(gaps) * 1000, 2))), flush=True)
    assert first - start < (last - start) / 2, "all arrivals waited for the full prefill"
    assert central, "the original stream stalled while admitting new requests"
    if one_token:
        assert all(r["output"] == 1 for r in rows)
        assert first_done_ms < 3440, f"first one-token response took {first_done_ms:.0f} ms"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--model", default="Qwen4-35B-A3B-oQ4e-mtp")
    parser.add_argument("--tag", default=uuid.uuid4().hex)
    log = parser.add_mutually_exclusive_group(required=True)
    log.add_argument("--server-log", type=Path, help="check this batch's server log for engagement")
    log.add_argument("--reference", action="store_true", help="measure another build without the engagement marker")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--spec-stop", action="store_true", help="check Gemma 4 EOS when prompt lookup yields to a batch")
    mode.add_argument("--one-token", action="store_true", help="check first completion on M4 Max")
    args = parser.parse_args()
    probe(args.port, args.model, args.tag, args.server_log, args.spec_stop, args.one_token)
