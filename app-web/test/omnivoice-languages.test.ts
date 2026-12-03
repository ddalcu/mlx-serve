import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { omniVoiceLanguages } from "../src/lib/state/omnivoice-languages";

// The select offers what the server accepts: a language only one side knows is missing or a named 400.
describe("OmniVoice languages", () => {
  it("are exactly the server's table", () => {
    const zig = readFileSync(`${import.meta.dirname}/../../src/plugins/omnivoice/languages.zig`, "utf8");
    const server = [...zig.matchAll(/\.\{ \.id = "([^"]*)", \.name = "([^"]*)" \}/g)].map((m) => `${m[1]} ${m[2]}`);
    expect(server).toHaveLength(646);
    expect(omniVoiceLanguages.map(([id, name]) => `${id} ${name}`).sort()).toEqual(server.sort());
  });
});
