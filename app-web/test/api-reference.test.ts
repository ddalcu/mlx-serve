import { describe, expect, it } from "vitest";
import { apiReference } from "../src/lib/core/console";

// Generated from `src/host/http/routes.zig` via `zig build routes-json`
// and kept in sync with the server's route table by `build-routes-test`.
const documented = new Set(apiReference.map((r) => r.path));

describe("API reference table", () => {
  it("lists the core server endpoints including /openapi.json", () => {
    expect(apiReference.length).toBeGreaterThan(30);
    expect(documented.has("/v1/chat/completions")).toBe(true);
    expect(documented.has("/props")).toBe(true);
    expect(documented.has("/openapi.json")).toBe(true);
  });

  it("describes every row and never repeats a method and path", () => {
    expect(apiReference.every((r) => r.description.trim() && /^(GET|POST|DELETE|WS)$/.test(r.method))).toBe(true);
    const keys = apiReference.map((r) => `${r.method} ${r.path}`);
    expect(new Set(keys).size).toBe(keys.length);
  });
});
