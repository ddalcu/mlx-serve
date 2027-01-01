#!/usr/bin/env python3
"""A stand-in for `splash serve-native` speaking protocol v21, for src/engines/splash/engine.zig's tests.

argv[2]/target/fake.json picks the behaviour; argv[2]/target/seen.json records argv and the environment's names."""

import json
import os
import struct
import sys
import time

READY, START, TOKENS, DONE, STATUS, WARMING = 0x0100, 0x0101, 0x0102, 0x0104, 0x0107, 0x010A
PROMPT_PROGRESS = 0x0108
REQUEST, CANCEL, STATUS_REQUEST, STOP = 0x0001, 0x0002, 0x0004, 0x0006
STOPPED, LENGTH, CANCELLED = 0, 1, 2
# Splash's own name for its memory report.
RESIDENT = 123456


def send(kind, payload):
    sys.stdout.buffer.write(b"SPLH" + struct.pack("<HHQ", 21, kind, len(payload)) + payload)
    sys.stdout.buffer.flush()


def read(n):
    data = sys.stdin.buffer.read(n)
    if len(data) < n:
        raise EOFError
    return data


def done(request, reason, generated):
    send(DONE, struct.pack("<QBBIIQQQIIIII", request, reason, 0, 3, generated, 1, 1, 2, 0, 0, 0, 0, 0))


def hang():
    while True:
        time.sleep(60)


def main():
    root = os.path.join(sys.argv[2], "target")
    with open(os.path.join(root, "fake.json")) as stream:
        config = json.load(stream)
    mode = config.get("mode", "ok")
    with open(os.path.join(root, "seen.json"), "w") as stream:
        json.dump({"argv": sys.argv[1:], "env": sorted(os.environ), "pid": os.getpid()}, stream)
    if mode == "hang_ready":
        hang()
    send(WARMING, struct.pack("<II", 1, 1))
    send(READY, struct.pack("<IIBIII", 4, 65536, 0, 248320, 8, 1) + struct.pack("<I", 7))
    live = {}
    while True:
        try:
            magic, _, kind, length = struct.unpack("<4sHHQ", read(16))
            payload = read(length)
        except EOFError:
            break
        assert magic == b"SPLH"
        if kind == STATUS_REQUEST:
            report = {"memory_actual": {"allocated_bytes": RESIDENT, "current_bytes": RESIDENT}}
            send(STATUS, payload + json.dumps(report).encode())
            if mode == "stall_stdin":
                hang()
            if mode == "die_after_ready":
                os._exit(1)
        elif kind == REQUEST:
            request = struct.unpack_from("<Q", payload, 0)[0]
            with open(os.path.join(root, "salts.txt"), "a") as stream:
                stream.write("%d %d\n" % struct.unpack_from("<QQ", payload, 86))
            if mode == "die_on_request":
                os._exit(1)
            if mode == "garbage_on_request":
                sys.stdout.buffer.write(b"NOPE" + bytes(12))
                sys.stdout.buffer.flush()
                hang()
            send(START, struct.pack("<QIIIBBBI", request, 0, config.get("matched", 0), config.get("prefix", 0), 0, 0, 0, 0))
            if config.get("progress"):
                send(PROMPT_PROGRESS, struct.pack("<QIQ", request, config.get("processed", 0), config.get("elapsed", 0)))
            for at in config.get("progress_at", []):
                send(PROMPT_PROGRESS, struct.pack("<QIQ", request, at, 0))
            if mode == "hold":
                live[request] = True
                continue
            tokens = config.get("tokens", [11, 12, 13])
            send(TOKENS, struct.pack("<QII", request, 0, len(tokens)) + struct.pack(f"<{len(tokens)}I", *tokens))
            if mode == "cancels_on_stop":
                live[request] = True
                continue
            done(request, LENGTH, len(tokens))
        elif kind in (CANCEL, STOP):
            request = struct.unpack("<Q", payload)[0]
            if live.pop(request, None):
                reason = STOPPED if kind == STOP and mode != "cancels_on_stop" else CANCELLED
                done(request, reason, 0)
    if mode == "ignore_eof":
        hang()


if __name__ == "__main__":
    main()
