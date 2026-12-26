#!/bin/bash
# Exercise a running local tool-capable server: tests/test_responses_apply_patch.sh [port]
set -euo pipefail
python3 - "${1:-11234}" <<'PY'
import json
import sys
import urllib.request

url = f"http://127.0.0.1:{int(sys.argv[1])}/v1/responses"
patch = "*** Begin Patch\n*** Add File: note.txt\n+hello\n*** End Patch"
tool = dict(type="custom", name="apply_patch", description="Apply a patch to files.")
choice = dict(type="custom", name="apply_patch")

def request(**body):
    payload = dict(model="mlx-serve", temperature=0, max_output_tokens=512, store=False, **body)
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        if not body.get("stream"):
            return json.load(response), []
        events = [json.loads(line[6:]) for line in response
                  if line.startswith(b"data: ") and line.strip() != b"data: [DONE]"]
    assert events[-1]["type"] == "response.completed"
    return events[-1]["response"], events

for stream in (False, True):
    prompt = "Call apply_patch once with this exact input, without a shell wrapper:\n" + patch
    response, events = request(tools=[tool], tool_choice=choice, input=prompt, stream=stream)
    assert response["tools"] == [tool] and response["tool_choice"] == choice
    call, = [item for item in response["output"] if item["type"] == "custom_tool_call"]
    assert call["name"] == "apply_patch" and call["call_id"] and "arguments" not in call
    assert isinstance(call["input"], str) and call["input"].strip()
    assert call["input"].strip().startswith("*** Begin Patch") and call["input"].strip().endswith("*** End Patch"), repr(call["input"])
    if stream:
        deltas = [e for e in events if e["type"] == "response.custom_tool_call_input.delta"]
        done, = [e for e in events if e["type"] == "response.custom_tool_call_input.done"]
        assert deltas and all(d["item_id"] == done["item_id"] == call["id"] for d in deltas)
        assert "".join(d["delta"] for d in deltas) == done["input"] == call["input"]
        assert any(e["type"] == "response.output_item.done" and e["item"] == call for e in events)
    print(f"PASS custom apply_patch stream={stream}")

result = dict(type="custom_tool_call_output", call_id=call["call_id"], output="Applied successfully.")
followup, _ = request(input=[dict(role="user", content="Apply the patch and summarize the result."),
                             call, result], tools=[tool], tool_choice="none")
assert not any(item["type"] in ("function_call", "custom_tool_call") for item in followup["output"])
assert any(part.get("text", "").strip() for item in followup["output"] if item["type"] == "message"
           for part in item.get("content", [])), followup["output"]
print("PASS follow-up accepts custom tool history with tools disabled")
PY
