#!/usr/bin/env python3
"""Run against a warm Gemma 4 server with prompt lookup, eight slots and --log-level debug."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier, Event
from urllib.request import Request, urlopen
from uuid import uuid4


def probe(port, model, log, tag):
    ready = Event()
    start = Barrier(7, timeout=30)
    offset = log.stat().st_size

    def stream(question, lead=False):
        body = dict(model=model, temperature=0, top_p=0.95, top_k=64, max_tokens=384 if lead else 64,
                    messages=[dict(role="user", content=question)], chat_template_kwargs={"enable_thinking": False},
                    stream=True, stream_options={"include_usage": True})
        if lead:
            body["enable_pld"] = False
        else:
            start.wait()
        request = Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        text, usage, reason = [], {}, None
        with urlopen(request, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    return "".join(text), usage["completion_tokens"], reason
                event = json.loads(raw)
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    reason = choice.get("finish_reason") or reason
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        text.append(content)
                        if lead and len(text) == 4:
                            ready.set()
        raise AssertionError("missing [DONE]")

    def join(i):
        values = [3 * j for j in range(1, 6 + i % 3)]
        return stream(f"[{tag}-facts-{i}] What integer is returned by Python len({values})? Output the integer only.")

    with ThreadPoolExecutor(max_workers=8) as pool:
        lead = pool.submit(stream, f"[{tag}-lead] Write an extensive report in 30 sections on railway infrastructure. "
                           "Provide concrete examples. Aim for 2500 words.", True)
        assert ready.wait(90), "lead did not start"
        replies = list(pool.map(join, range(7)))
        lead.result()
    print(replies)
    digits = 0
    for text, count, reason in replies:
        assert "<turn|>" not in text, text
        if len(text) == 1 and text in "0123456789":
            assert (count, reason) == (1, "stop"), (text, count, reason)
            digits += 1
    assert digits, "no single-digit answer to check"
    with log.open("rb") as server:
        server.seek(offset)
        batch = server.read()
        assert b"pld=disabled (company:" in batch, "no prompt lookup handoff"
        assert b"[batched] stopped on a bare EOS lookahead" in batch, "no batched EOS handoff"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--tag", default=uuid4().hex)
    args = parser.parse_args()
    probe(args.port, args.model, args.server_log, args.tag)
