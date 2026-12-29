#!/usr/bin/env python3
"""Exercise unload on a private text server configured like test_model_queue.py."""
from contextlib import closing
import base64
import http.client
import json
import os
import select
import socket
import sys
import time
import urllib.parse
import urllib.request


def main(base):
    def get(path):
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return r.read()

    def model():
        row, = [m for m in json.loads(get("/v1/models"))["data"]
                if m["meta"].get("max_concurrent") == 1 and not m["id"].endswith("+glp")]
        return row

    name = model()["id"]
    url = urllib.parse.urlsplit(base)

    def post(path, **fields):
        conn = http.client.HTTPConnection(url.netloc, timeout=8)
        conn.request("POST", path, json.dumps(dict(model=name, **fields)), {"Content-Type": "application/json"})
        return conn

    def wait_until(ready):
        end = time.monotonic() + 5
        while not ready():
            assert time.monotonic() < end, model()["state"]
            time.sleep(.01)

    with socket.create_connection((url.hostname, url.port), timeout=8) as sock, sock.makefile("rb") as reader:
        key = base64.b64encode(os.urandom(16)).decode()
        sock.sendall((f"GET /v1/responses?model={urllib.parse.quote(name)} HTTP/1.1\r\nHost: {url.netloc}\r\n"
                      f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                      "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        assert b" 101 " in reader.readline()
        while reader.readline() not in (b"\r\n", b""):
            pass

        def turn():
            data = b'{"type":"response.create","input":"a!","max_output_tokens":4,"temperature":0}'
            mask = os.urandom(4)
            sock.sendall(bytes([0x81, 0x80 | len(data)]) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))
            while True:
                op, n = reader.read(2)
                assert op == 0x81
                if n >= 126:
                    n = int.from_bytes(reader.read(2 if n == 126 else 8), "big")
                event = json.loads(reader.read(n))
                if event["type"] in ("response.completed", "response.incomplete", "response.failed", "error"):
                    return event

        assert turn()["type"] in ("response.completed", "response.incomplete")
        with closing(post("/v1/unload-model")) as unload:
            wait_until(lambda: model()["state"] != "ready")
            with closing(post("/tokenize", content="a!")) as competing:
                gauge = f'mlx_serve:model_requests_in_flight{{model="{name}"}} 1'
                wait_until(lambda: select.select([competing.sock], [], [], 0)[0] or gauge in get("/metrics").decode())
                event = turn()
                print("turn", event["type"], event.get("status"), "state", model()["state"],
                      "pending HTTP replies",
                      2 - len(select.select([competing.sock, unload.sock], [], [], .2)[0]))
                assert event["type"] in ("response.completed", "response.incomplete"), event
                for request in (unload, competing):
                    with request.getresponse() as r:
                        assert r.status == 200, r.read()
        print("PASS unload, HTTP admission and next turn finished on the same socket")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Pass a dedicated server URL. This test unloads its capped model.")
    main(sys.argv[1])
