#!/usr/bin/env bash
# Run against a loaded Clef pack or the tiny conformance fixture.
set -euo pipefail
python3 - "${CLEF_HTTP_URL:-http://127.0.0.1:8080}" "${1:-mlx-community/clef-flash-4bit}" <<'PY'
import json, sys, urllib.error, urllib.request

def decide(**options):
    body = dict(model=sys.argv[2], state="The order arrived with a broken handle.",
                questions={"refund": {"type": "noul", "instructions": "Refund the order?"}}, **options)
    req = urllib.request.Request(sys.argv[1] + "/v1/decisions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as reply:
        return reply.read()

full = decide()
usage = json.loads(full)["usage"]
n = usage["input_tokens"]
assert usage == {"input_tokens": n, "output_tokens": 0}
assert decide(max_length=n, truncate=False) == full
cut = json.loads(decide(max_length=n - 3))
assert cut["usage"] == {"input_tokens": n - 3, "output_tokens": 0, "truncated_tokens": 3}
for fields, reason in [(dict(max_length=n - 3, truncate=False), f"exceed the {n - 3}-token context limit"),
                       (dict(max_length=16385), "max_length must be an integer from 1 to"),
                       (dict(max_length=0), "max_length"), (dict(max_length=1), "1-token")]:
    try:
        decide(**fields)
    except urllib.error.HTTPError as error:
        assert error.code == 400 and reason in error.read().decode()
    else:
        raise AssertionError(fields)
print("PASS Clef exact fit, state truncation and named refusals")
PY
