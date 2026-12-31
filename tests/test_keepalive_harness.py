"""Check the release keepalive gate using a private loopback HTTP listener."""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest


class KeepaliveTest(unittest.TestCase):
    def test_fast_streams(self):
        seen = set()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                seen.add(self.path)
                if fault == "http":
                    self.send_error(503)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if fault == "eof":
                    return
                if fault == "error":
                    self.wfile.write(b'event: error\ndata: {"error":{"message":"interrupted"}}\n\n')
                if fault == "pass":
                    self.wfile.write(b": keepalive\n\n")
                    call = {"name": "write_file", "arguments": '{"content":"OK"}'}
                    entries = {
                        "/v1/chat/completions": [{"choices": [{"delta": {"tool_calls": [{"function": call}]}}]}],
                        "/v1/messages": [{"content_block": {"type": "tool_use", "name": "write_file"}},
                                         {"delta": {"type": "input_json_delta", "partial_json": call["arguments"]}}],
                        "/v1/responses": [{"item": dict(call, type="function_call")}],
                    }
                    for event in entries[self.path]:
                        line = json.dumps(event, separators=(",", ":"))
                        self.wfile.write(("data: " + line + "\n\n").encode())
                last = {"/v1/chat/completions": "[DONE]", "/v1/messages": '{"type":"message_stop"}',
                        "/v1/responses": '{"type":"response.completed"}'}[self.path]
                self.wfile.write(("data: " + last + "\n\n").encode())

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as api:
            child = Path(tmp) / "server"
            child.write_text("#!/bin/sh\nexec /bin/sleep 30\n")
            child.chmod(0o700)
            env = dict(PATH=os.environ["PATH"], HOME=tmp, TMPDIR=tmp, NO_PROXY="*", KEEPALIVE_TEST_MODEL=tmp,
                       MLX_SERVE_BINARY=str(child))
            threading.Thread(target=api.serve_forever, args=(0.05,), daemon=True).start()
            try:
                for fault in ("ok", "http", "error", "eof", "pass"):
                    with self.subTest(fault=fault):
                        seen.clear()
                        env["MIN_BUFFER_S"] = "0" if fault == "pass" else "8"
                        run = subprocess.run(["/bin/bash", Path(__file__).with_name("test_stream_keepalive.sh"),
                                              str(api.server_port)], env=env, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, text=True, timeout=10)
                        self.assertEqual(seen, {"/v1/chat/completions", "/v1/messages", "/v1/responses"}, run.stdout)
                        self.assertEqual(run.returncode, 0 if fault in ("ok", "pass") else 1, run.stdout)
                        self.assertEqual("ALL PASS" in run.stdout, fault == "pass", run.stdout)
                        if fault == "ok":
                            self.assertIn("SKIP", run.stdout)
            finally:
                api.shutdown()


if __name__ == "__main__":
    unittest.main()
