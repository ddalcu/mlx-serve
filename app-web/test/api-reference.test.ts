import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { apiReference } from "../src/lib/core/console";

// Generated from `src/host/http/routes.zig` via `zig build routes-json`.
const routerZig = readFileSync(`${import.meta.dirname}/../../src/host/http/router.zig`, "utf8");
const dispatched = [...new Set([...routerZig.matchAll(/isRoute\([^,]+,\s*"([^"]+)"\)/g)].map((m) => m[1]!))];
const documented = new Set(apiReference.map((r) => r.path));

describe("API reference vs the server's route table", () => {
  it("covers every router.zig dispatch literal", () => {
    expect(apiReference.length).toBeGreaterThan(30);
    expect(documented.has("/v1/chat/completions")).toBe(true);
    expect(documented.has("/openapi.json")).toBe(true);
    expect(dispatched.filter((p) => !documented.has(p))).toEqual([]);
  });

  it("describes every row and never repeats a method and path", () => {
    expect(apiReference.every((r) => r.description.trim() && /^(GET|POST|DELETE|WS)$/.test(r.method))).toBe(true);
    const keys = apiReference.map((r) => `${r.method} ${r.path}`);
    expect(new Set(keys).size).toBe(keys.length);
  });
});
