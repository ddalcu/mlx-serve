#!/usr/bin/env python3
"""Check a running server with a provider and LAN peer sharing a name.

Usage: python3 tests/test_provider_lan_collision.py http://127.0.0.1:21435
Requires advertised image/video models on that peer. Requests omit the prompt
so the peer rejects them before generation; unloaded weights may cold-load.
"""
import json
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=30) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def main():
    base = sys.argv[1].rstrip("/")
    _, providers = request(base, "/v1/providers")
    names = {p["name"] for p in providers["providers"]}
    _, models = request(base, "/v1/models")
    checked = set()
    for model in models["data"]:
        host = model.get("provider") or model.get("lan_peer")
        if host not in names:
            continue
        for capability, path in [("image", "/v1/images/generations"), ("video", "/v1/video/generations")]:
            if capability not in model.get("capabilities", []) or capability in checked:
                continue
            status, reply = request(base, path, {"model": model["id"]})
            message = reply.get("error", {}).get("message", "")
            assert status == 400 and "prompt" in message.lower(), (path, status, reply)
            assert "chat/completions only" not in message, reply
            checked.add(capability)
            print(f"PASS: {capability} reaches {host} via the media endpoint")
    assert checked == {"image", "video"}, f"Need both image and video models with a configured provider's name; checked {checked}"


if __name__ == "__main__":
    main()
