#!/usr/bin/env python3
"""Exercise a running DeepSeek-V4.1 pipeline with two direct workers.

Run after loading the same pack on all three Macs. Use a dedicated cluster
with room for a 17k prompt and no other requests during the check.
"""
import argparse
import json
import urllib.request


def request(url, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def cluster(url):
    group = request(url, "/props")["cluster"]
    workers = group["workers"]
    if not (group["mode"] == "pipeline" and group["size"] == 3 and group["joined"]
            and group["worker_ready"] and not group["worker_gone"]
            and [worker["rank"] for worker in workers] == [1, 2]
            and all(worker["resident_mib"] > 0 for worker in workers)):
        raise RuntimeError("Expected two ready pipeline workers")
    (a, b), (c, d) = [worker["layers"] for worker in workers]
    if not 0 <= a < b <= c < d <= group["layers"]:
        raise RuntimeError(f"Invalid worker layers [{a}, {b}), [{c}, {d})")
    return group


def check(url, prompt, expected, min_tokens=1):
    before = cluster(url)
    result = request(url, "/v1/chat/completions", {
        "model": before["model"], "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False},
    })
    tokens = result["usage"]["prompt_tokens"]
    answer = result["choices"][0]["message"]["content"].strip()
    if tokens < min_tokens or answer != expected:
        raise RuntimeError(f"Got {tokens} input tokens and {answer!r}, expected {expected!r}")
    after = cluster(url)
    if after["model"] != before["model"] or after["exchanges"] <= before["exchanges"]:
        raise RuntimeError("No new exchanges on this pipeline")
    print(f"PASS: {tokens} input tokens, {answer}, layers {[w['layers'] for w in after['workers']]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="e.g. http://127.0.0.1:8080")
    url = parser.parse_args().url.rstrip("/")
    records = [f"Box {i:05d} has passed the routine inventory inspection.\n" for i in range(1250)]
    records[615] = "The dispatch code for the orange parcel is 739251.\n"
    prompt = ("Please read the following records.\n" + "".join(records)
              + "\nWhat is the dispatch code for the orange parcel? Reply only with the six digits.")
    check(url, prompt, "739251", min_tokens=8193)
    check(url, "Return exactly the word MANGO and nothing else.", "MANGO")


if __name__ == "__main__":
    main()
