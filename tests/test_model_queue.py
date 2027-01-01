#!/usr/bin/env python3
"""Run against a fresh server with --metrics and one model limited in
~/.mlx-serve/model-settings.json. Use the model's absolute path, for example

    {"/models/llama": {"max_concurrent": 1, "queue": 1, "queue_timeout_s": 2, "alias": "test"}}

    tests/test_model_queue.py http://127.0.0.1:11234 [recording.wav]

With Nemotron, use speech past 185 s so timing requires multiple pieces.
Without a WAV, hold a large tokenize reply open on a small text model.
With an image model, hold a long image job open instead.
Enable a GLP vector on that model to test its +glp variant too.
"""
import concurrent.futures
from contextlib import closing
import http.client
import json
from pathlib import Path
import socket
import sys
import time
import urllib.parse
import urllib.request


def main(base, clip=None):
    def get(path):
        with urllib.request.urlopen(base + path, timeout=10) as response:
            return response.read()

    models = json.loads(get("/v1/models"))["data"]
    model, = [m for m in models if m["loaded"] and "max_concurrent" in m["meta"]
              and not m["id"].endswith("+glp")]
    name = model["id"]
    glp = name + "+glp"
    image = "image" in model["capabilities"]
    assert model["meta"]["max_concurrent"] == 1

    def counts():
        lines = dict(line.split() for line in get("/metrics").decode().splitlines()
                     if line.startswith("mlx_serve:model_requests_"))
        return tuple(int(lines[f'mlx_serve:model_requests_{key}{{model="{name}"}}'])
                     for key in ("in_flight", "queued", "rejected_total"))

    def wait_for(expected):
        end = time.monotonic() + 5
        while (actual := counts()) != expected:
            assert time.monotonic() < end, (actual, expected)
            time.sleep(.02)

    def transcribe():
        fields = {"model": name, "temperature": "0", "response_format": "verbose_json",
                  "timestamp_granularities[]": "word"}
        data = b"".join(f'--audio\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                        for k, v in fields.items())
        data += (b'--audio\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
                 b'Content-Type: audio/wav\r\n\r\n' + Path(clip).read_bytes() + b'\r\n--audio--\r\n')
        req = urllib.request.Request(base + "/v1/audio/transcriptions", data,
                                     {"Content-Type": "multipart/form-data; boundary=audio"})
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.load(response)

    def draw(conn, steps):
        conn.request("POST", "/v1/images/generations",
                     json.dumps({"model": name, "prompt": "a red apple", "size": "512x512",
                                 "steps": steps, "stream": True}),
                     {"Content-Type": "application/json"})

    def submit(target=model.get("alias", name)):
        conn = http.client.HTTPConnection(urllib.parse.urlsplit(base).netloc, timeout=60)
        if image:
            draw(conn, 1)
            return conn
        conn.request("POST", "/v1/chat/completions",
                     json.dumps({"model": target, "max_tokens": 1, "messages": [{"role": "user", "content": "Hi"}]}),
                     {"Content-Type": "application/json"})
        return conn

    def rejected(conn, reason):
        with conn.getresponse() as response:
            assert response.status == 429 and int(response.getheader("Retry-After")) >= 1
            error = json.load(response)["error"]
            assert error["type"] == "rate_limit_error" and error["reason"] == reason, error
            assert name in error["message"] and "limit 1" in error["message"], error
            print("PASS", reason, error["message"])
        conn.close()

    wait_for((0, 0, 0))
    held = http.client.HTTPConnection(urllib.parse.urlsplit(base).netloc, timeout=30)
    with closing(held), concurrent.futures.ThreadPoolExecutor(1) as pool:
        if clip:
            speech = pool.submit(transcribe)
        elif image:
            draw(held, 100)
        else:
            held.connect()
            held.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
            held.request("POST", "/tokenize", json.dumps({"model": name, "content": "a!" * (2**21)}),
                         {"Content-Type": "application/json"})
            reply = held.getresponse()
            assert reply.status == 200
        wait_for((1, 0, 0))
        dropped = submit()
        wait_for((1, 1, 0))
        rejected(submit(), "queue_full")
        dropped.close()
        wait_for((1, 0, 1))
        start = time.monotonic()
        rejected(submit(), "queue_timeout")
        assert 1.9 <= time.monotonic() - start < 5
        if clip:
            result = speech.result()
            assert result["text"] and result["words"][-1]["end"] > 185
        elif image:
            # A cold job can take longer than the queue timeout to send its first event.
            reply = held.getresponse()
            assert reply.status == 200
            with closing(submit()) as queued:
                wait_for((1, 1, 2))
                reply.close()
                held.close()
                with queued.getresponse() as response:
                    assert response.status == 200, response.read()
                    assert b'"type":"complete"' in response.read()
            print("PASS queued image completed once the running job's client left")
        elif any(m["id"] == glp for m in models):
            with closing(submit(glp)) as queued:
                wait_for((1, 1, 2))
                assert reply.read().endswith(b"]}")
                with queued.getresponse() as response:
                    assert response.status == 200, response.read()
                    assert json.load(response)["choices"]
            print("PASS", glp, "queued behind", name, "and completed")
        else:
            print("SKIP", glp, "not offered")
            assert counts() == (1, 0, 2)
            assert reply.read().endswith(b"]}")
    wait_for((0, 0, 2))
    print("PASS queued disconnect and all slots released")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print("SKIP pass server URL and optionally a long speech WAV")
        sys.exit(0)
    main(*sys.argv[1:])
