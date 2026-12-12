// QWEN4_TEST_MODEL=<35B pack> node tests/test_qwen4_wide_mtp.mjs [port]
import { deepStrictEqual, ok } from "node:assert/strict";
import { spawn } from "node:child_process";
import { request } from "node:http";
import { once } from "node:events";
import { setTimeout as wait } from "node:timers/promises";

const model = process.env.QWEN4_TEST_MODEL;
if (!model) {
  console.log("SKIP: set QWEN4_TEST_MODEL to a local Qwen4 35B MTP pack on M5 Ultra");
  process.exit(0);
}
const port = Number(process.argv[2] || 18574);
async function cohort() {
  const clients = Array.from({ length: 64 }, (_, i) => {
    const prompt = "Trial " + i + "\nWrite a TypeScript function `retryWithBackoff<T>(fn, options)` that retries an async operation with exponential backoff and jitter. Include the type signature, JSDoc, and inline comments explaining the backoff maths.";
    const body = JSON.stringify({ model: "mlx-serve", messages: [{ role: "user", content: prompt }], temperature: 0, max_tokens: 64 });
    const req = request({ host: "127.0.0.1", port, method: "POST", path: "/v1/chat/completions",
      headers: { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(body) }, agent: false });
    const ready = once(req, "socket").then(([socket]) => socket.connecting && once(socket, "connect"));
    const result = once(req, "response").then(async ([res]) => {
      let data = "";
      for await (const chunk of res) data += chunk;
      const reply = JSON.parse(data);
      if (reply.usage?.completion_tokens !== 64) throw Error("Short or failed request " + i + " " + data.slice(0, 160));
      const { reasoning_content, content } = reply.choices[0].message;
      if (!reasoning_content && !content) throw Error("Empty stream " + i);
      return [reasoning_content, content];
    });
    req.setTimeout(120000, () => req.destroy(Error("timeout")));
    req.flushHeaders();
    return { ready, send: () => req.end(body), result };
  });
  await Promise.all(clients.map(c => c.ready));
  // Keep the same request in the solo prefill before the other 63 arrive.
  clients[0].send();
  await wait(6);
  for (const c of clients.slice(1)) c.send();
  return Promise.all(clients.map(c => c.result));
}

async function run(depth) {
  const args = depth ? ["--mtp", "--mtp-min-depth", String(depth), "--mtp-max-depth", String(depth)] : ["--no-mtp"];
  const server = spawn(process.env.MLX_SERVE_BINARY || "./zig-out/bin/mlx-serve", [
    "--serve", "--model", model, "--host", "127.0.0.1", "--port", String(port), "--ctx-size", "16384",
    "--prefix-cache-entries", "0", "--no-pld", "--kv-quant", "off", "--max-concurrent", "64",
    "--warmup-full", "--log-level", "info", ...args,
  ], { env: { ...process.env, MLX_SERVE_DIAG: depth ? "qwen4-wide-mtp" : "" } });
  let log = "";
  for (const pipe of [server.stdout, server.stderr]) pipe.on("data", chunk => { log += chunk; });
  const closed = once(server, "close");
  try {
    for (let i = 0; i < 2400 && !log.includes("Server listening on http://127.0.0.1:"); i++) {
      if (server.exitCode !== null || server.signalCode) throw Error(log.slice(-800));
      await wait(100);
    }
    ok(log.includes("Server listening on http://127.0.0.1:"), log.slice(-800));
    const replies = await cohort();
    ok(log.includes("batched-prefill] engaged (rows=63 "), "Admission changed before the first tick");
    const path = depth ? "gdn batched verify engaged (slots=64, width=" + (depth + 1) + ")" : "gdn batched decode engaged (slots=64)";
    ok(log.includes(path), "Missing " + path);
    return replies;
  } finally {
    server.kill("SIGTERM");
    await closed;
  }
}

const plain = await run(0);
for (const depth of [1, 2, 3]) {
  const replies = await run(depth);
  replies.forEach((reply, i) => deepStrictEqual(reply, plain[i], "depth " + depth + " lane " + i));
  console.log("PASS", depth, "drafts, 64 identical responses");
}
