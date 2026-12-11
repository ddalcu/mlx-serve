import { describe, expect, it } from "vitest";
import { Client } from "../src/lib/core/client";
import { chat } from "../src/lib/core/chat";
import {
  addGlp,
  glpEffective,
  glpField,
  glpLabel,
  listGlp,
  normalizeGlp,
  parseGlpVectors,
  parsePropsGlp,
  type GlpVector,
} from "../src/lib/core/glp";
import { newSession, requestFor } from "../src/lib/state/chat-state.svelte";
import type { Model } from "../src/lib/core/models";

const model = { id: "m", capabilities: ["chat"], meta: {} } as Model;
const vector: GlpVector = {
  id: "0123456789abcdef",
  name: "Angry",
  layers: 4,
  firstLayer: 2,
  lastLayer: 5,
  width: 8,
  alphaDefault: 1.5,
  baseModel: "qwen4",
  hook: "resid",
  launch: false,
};
const launch = { name: "Launch", layers: 2, firstLayer: 0, lastLayer: 1, alpha: 1.2, hook: "resid" };

describe("GLP request field", () => {
  it("sends nothing for auto, false for off, and the vector or launch alpha otherwise", () => {
    expect(glpField(undefined)).toEqual({});
    expect(glpField("auto")).toEqual({});
    expect(glpField("off")).toEqual({ glp: false });
    expect(glpField({ id: vector.id, alpha: 0.5 })).toEqual({ glp: { id: vector.id, alpha: 0.5 } });
    expect(glpField({ alpha: 0.5 })).toEqual({ glp: { alpha: 0.5 } });
  });

  it("rides on the chat request for every state and is absent for auto", () => {
    const session = newSession("http://host:1", "m");
    expect(requestFor(session, model).glp).toBeUndefined();
    session.settings.glp = "off";
    expect(requestFor(session, model).glp).toBe(false);
    session.settings.glp = { id: vector.id, alpha: 0.5 };
    expect(requestFor(session, model).glp).toEqual({ id: vector.id, alpha: 0.5 });
    session.settings.glp = { alpha: 0.5 };
    expect(requestFor(session, model).glp).toEqual({ alpha: 0.5 });
  });
});

describe("GLP effective state", () => {
  it("is off when nothing steers, and the launch default is marked auto", () => {
    expect(glpEffective("auto", [], null)).toEqual({ steered: false, auto: false, name: "", alpha: 0 });
    expect(glpEffective("off", [vector], launch)).toEqual({ steered: false, auto: false, name: "", alpha: 0 });
    expect(glpEffective("auto", [], launch)).toEqual({ steered: true, auto: true, name: "Launch", alpha: 1.2 });
  });

  it("names a chosen vector; one the server no longer lists is said to be unloaded, and keeps the launch name for a launch alpha", () => {
    expect(glpEffective({ id: vector.id, alpha: 2 }, [vector], launch)).toEqual({ steered: true, auto: false, name: "Angry", alpha: 2 });
    // Until the list is read the name is not known yet: the id stands in, and nothing is called unloaded.
    expect(glpEffective({ id: "ffffffffffffffff", alpha: 2 }, [], launch, false)).toEqual({ steered: true, auto: false, name: "ffffffffffffffff", alpha: 2 });
    expect(glpEffective({ id: "ffffffffffffffff", alpha: 2 }, [vector], launch)).toEqual({ steered: true, auto: false, name: "an unloaded vector", alpha: 2, missing: true });
    expect(glpEffective({ alpha: 0.4 }, [vector], launch)).toEqual({ steered: true, auto: false, name: "Launch", alpha: 0.4 });
  });

  it("labels the chip with the vector and one-decimal strength, or off", () => {
    expect(glpLabel(glpEffective("auto", [], null))).toBe("GLP off");
    expect(glpLabel(glpEffective({ id: vector.id, alpha: 1 }, [vector], launch))).toBe("GLP · Angry · α 1.0");
  });
});

describe("GLP parsing", () => {
  it("maps GET /v1/glp rows and drops rows without an id or name", () => {
    expect(
      parseGlpVectors({
        data: [
          { id: vector.id, name: "Angry", layers: 4, first_layer: 2, last_layer: 5, width: 8, alpha_default: 1.5, base_model: "qwen4", hook: "resid", launch: true },
          { id: "x" },
          { name: "no id" },
        ],
      }),
    ).toEqual([{ ...vector, launch: true }]);
    expect(parseGlpVectors({ data: [] })).toEqual([]);
    expect(parseGlpVectors({})).toEqual([]);
  });

  it("reads the launch vector from /props and ignores a missing one", () => {
    expect(parsePropsGlp({ name: "Launch", layers: 2, first_layer: 0, last_layer: 1, alpha: 1.2, hook: "resid" })).toEqual(launch);
    expect(parsePropsGlp(undefined)).toBeNull();
    expect(parsePropsGlp({ layers: 2 })).toBeNull();
  });

  it("normalizes a stored choice, treating anything unusable as auto", () => {
    expect(normalizeGlp(undefined)).toBe("auto");
    expect(normalizeGlp("off")).toBe("off");
    expect(normalizeGlp({ id: vector.id, alpha: 2 })).toEqual({ id: vector.id, alpha: 2 });
    expect(normalizeGlp({ alpha: 2 })).toEqual({ alpha: 2 });
    expect(normalizeGlp({ id: vector.id, alpha: "2" })).toBe("auto");
    expect(normalizeGlp({ id: vector.id })).toBe("auto");
  });
});

describe("GLP API", () => {
  it("lists vectors and posts a path, returning the added row", async () => {
    const calls: { method: string; body: unknown }[] = [];
    const fetch = async (_input: string | URL | Request, init: RequestInit = {}) => {
      calls.push({ method: init.method ?? "GET", body: init.body ? JSON.parse(String(init.body)) : undefined });
      const row = { id: vector.id, name: "Angry", layers: 4, first_layer: 2, last_layer: 5, width: 8, alpha_default: 1.5, base_model: "qwen4", hook: "resid", launch: false };
      return new Response(JSON.stringify(init.method === "POST" ? row : { data: [row] }), { status: 200, headers: { "content-type": "application/json" } });
    };
    const client = new Client("http://host:1", { fetch });
    expect(await listGlp(client)).toEqual([vector]);
    expect(await addGlp(client, "/tmp/angry.gguf")).toEqual(vector);
    expect(calls).toEqual([
      { method: "GET", body: undefined },
      { method: "POST", body: { path: "/tmp/angry.gguf" } },
    ]);
  });

  it("surfaces the server's refusal message on a chat request and keeps the field", async () => {
    let body: Record<string, unknown> | undefined;
    const fetch = async (_input: string | URL | Request, init: RequestInit = {}) => {
      body = JSON.parse(String(init.body));
      return new Response(JSON.stringify({ error: { message: "vector does not fit this model" } }), { status: 400, headers: { "content-type": "application/json" } });
    };
    const client = new Client("http://host:1", { fetch });
    await expect(chat(client, { model: "m", messages: [], glp: { id: vector.id, alpha: 1 } }).next()).rejects.toThrow(/vector does not fit this model/);
    expect(body?.glp).toEqual({ id: vector.id, alpha: 1 });
  });
});
