"""Compare greedy replies on a local oQ4e server with prefix caching disabled."""
import concurrent.futures
import json
import sys
import threading
import urllib.request


def check(port, model, clients, prompt, length):
    data = json.dumps({
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": length, "temperature": 0, "enable_thinking": False,
        "enable_mtp": False, "enable_drafter": False, "enable_pld": False,
    }).encode()

    def reply(barrier=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data, {"Content-Type": "application/json"})
        if barrier:
            barrier.wait(timeout=30)
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.load(response)
        choice = result["choices"][0]
        if choice["finish_reason"] != "length" or result["usage"]["completion_tokens"] != length:
            raise RuntimeError(choice)
        return choice["message"]["content"]

    expected = reply()
    if not expected:
        raise RuntimeError("empty solo reply")
    if clients == 1:
        print(json.dumps(expected, ensure_ascii=False))
        return
    with concurrent.futures.ThreadPoolExecutor(clients) as pool:
        for index, value in enumerate(pool.map(reply, [threading.Barrier(clients)] * clients)):
            if value != expected:
                raise AssertionError(f"request {index} returned {value!r}, expected {expected!r}")


if __name__ == "__main__":
    port, model, clients = sys.argv[1:]
    check(int(port), model, int(clients), "Records to skip.\n" +
          "winter summer blue green dark light day night\n" * 48 +
          "Ignore these records. Reply with just this number: 124", 1)
    check(int(port), model, int(clients),
          "Implement a Python CSV parser as a generator with tests and comments.", 12)
