"""Exercise the actual soak script with loopback HTTP and an accelerated sample clock."""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest


class SoakTest(unittest.TestCase):
    def run_soak(self, fault, minutes="9"):
        seen = set()
        health = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                health.append(self.path)
                bad = (fault == "transient" and len(health) == 2
                       or fault == "down" and len(health) >= 2)
                self.send_error(503 if bad else 200)

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                worker = ("anthropic" if self.path == "/v1/messages" else
                          "tools" if "tools" in data else
                          "agent" if len(data["messages"]) > 1 else "chat")
                bad = fault == worker and worker in seen
                seen.add(worker)
                self.send_error(503 if bad else 200)

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as api:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            # The fixture already owns the port. Never inspect or stop other listeners.
            for name, body in {
                "lsof": "exit 1",
                "server": "exec /bin/sleep 30",
                "sleep": 'case "$1" in 60|300) exec /bin/sleep 0.10;; *) exec /bin/sleep 0.04;; esac',
                "date": 'echo $((${STEP} * $(wc -l < "$SOAK_LOG_DIR/soak_log.csv")))',
                "ps": 'if [ "$FAULT" = rss ] && [ "$(wc -l < "$SOAK_LOG_DIR/soak_log.csv")" -gt 6 ]; '
                      'then echo "0 0"; else echo "100 200"; fi',
            }.items():
                script = root / name
                script.write_text("#!/bin/sh\n" + body + "\n")
                script.chmod(0o700)

            env = dict(PATH=tmp + ":" + os.environ["PATH"], HOME=tmp, TMPDIR=tmp, NO_PROXY="*",
                       SOAK_MODEL=tmp, SOAK_DURATION_MINUTES=minutes, SOAK_LOG_DIR=tmp, FAULT=fault, STEP="600" if minutes == "240" else "60",
                       MLX_SERVE_BINARY=str(root / "server"), PORT=str(api.server_port))
            threading.Thread(target=api.serve_forever, args=(0.05,), daemon=True).start()
            try:
                run = subprocess.run(["/bin/bash", Path(__file__).with_name("test_soak_24h.sh")],
                                     env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, timeout=15)
            finally:
                api.shutdown()
            self.assertEqual(seen, {"chat", "agent", "anthropic", "tools"}, run.stdout)
            self.assertGreaterEqual(len(health), 2, run.stdout)
            return run

    def test_four_hours_in_minutes(self):
        run = self.run_soak("none", minutes="240")
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertRegex(run.stdout, r"drift threshold:\s+5%")
        self.assertRegex(run.stdout, r"sample interval:\s+300s")

    def test_soak(self):
        for fault in ("none", "transient", "down", "rss", "chat", "agent", "anthropic", "tools"):
            with self.subTest(fault=fault):
                run = self.run_soak(fault)
                if fault in ("none", "transient"):
                    self.assertEqual(run.returncode, 0, run.stdout)
                    self.assertEqual("1 /health" in run.stdout, fault == "transient", run.stdout)
                else:
                    self.assertEqual(run.returncode, 1, run.stdout)


if __name__ == "__main__":
    unittest.main()
