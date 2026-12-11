import { describe, expect, it } from "vitest";
import { Client } from "../src/lib/core/client";
import { chat } from "../src/lib/core/chat";
import {
  fetchGlp,
  glpEffective,
  glpField,
  glpLabel,
  glpPath,
  normalizeGlp,
  parseGlpState,
  parseGlpVectors,
  parsePropsGlp,
  saveGlp,
  type GlpVector,
} from "../src/lib/core/glp";
import { newSession, requestFor } from "../src/lib/state/chat-state.svelte";
import type { Model } from "../src/lib/core/models";

const model = { id: "m", capabilities: ["chat"], meta: {} } as Model;
const vector: GlpVector = {
  id: "0123456789abcdef",
  path: "/tmp/angry.gguf",
  name: "Angry",
  layers: 4,
  firstLayer: 2,
  lastLayer: 5,
  width: 8,
  alpha: 1.5,
  default: false,
  problem: null,
};
const launch = { id: "aaaaaaaaaaaaaaaa", name: "Launch", layers: 2, firstLayer: 0, lastLayer: 1, alpha: 1.2, hook: "resid" };
const launchRow = { id: launch.id, name: launch.name, layers: launch.layers, first_layer: launch.firstLayer, last_layer: launch.lastLayer, alpha: launch.alpha, hook: launch.hook };
const vectorRow = { id: vector.id, path: vector.path, name: vector.name, layers: vector.layers, first_layer: vector.firstLayer, last_layer: vector.lastLayer, width: vector.width, alpha: vector.alpha, default: vector.default, problem: vector.problem };
const broken: GlpVector = { ...vector, id: null, name: "Broken", path: "/tmp/broken.gguf", alpha: 1, problem: "unreadable file" };

describe("GLP request field", () => {
  it("sends nothing for auto, false for off, and the vector or default alpha otherwise", () => {
    expect(glpField(undefined)).toEqual({});
    expect(glpField("auto")).toEqual({});
    expect(glpField("off")).toEqual({ glp: false });
    expect(glpField({ id: vector.id!, alpha: 0.5 })).toEqual({ glp: { id: vector.id, alpha: 0.5 } });
    expect(glpField({ alpha: 0.5 })).toEqual({ glp: { alpha: 0.5 } });
  });

  it("rides on the chat request for every state and is absent for auto", () => {
    const session = newSession("http://host:1", "m");
    expect(requestFor(session, model).glp).toBeUndefined();
    session.settings.glp = "off";
    expect(requestFor(session, model).glp).toBe(false);
    session.settings.glp = { id: vector.id!, alpha: 0.5 };
    expect(requestFor(session, model).glp).toEqual({ id: vector.id, alpha: 0.5 });
    session.settings.glp = { alpha: 0.5 };
    expect(requestFor(session, model).glp).toEqual({ alpha: 0.5 });
  });
});

describe("GLP effective state", () => {
  it("is off when nothing steers, and the model default is marked auto", () => {
    expect(glpEffective("auto", [], null)).toEqual({ steered: false, auto: false, name: "", alpha: 0, problem: false });
    expect(glpEffective("off", [vector], launch)).toEqual({ steered: false, auto: false, name: "", alpha: 0, problem: false });
    expect(glpEffective("auto", [], launch)).toEqual({ steered: true, auto: true, name: "Launch", alpha: 1.2, problem: false });
  });

  it("names a chosen vector, and never presents an unknown id as steering or as a name", () => {
    expect(glpEffective({ id: vector.id!, alpha: 2 }, [vector], launch)).toEqual({ steered: true, auto: false, name: "Angry", alpha: 2, problem: false });
    // Before the list answers the choice is unconfirmed; after an empty list it is unavailable. Neither shows the id.
    expect(glpEffective({ id: "ffffffffffffffff", alpha: 2 }, [], launch, false)).toEqual({ steered: false, auto: false, name: "", alpha: 0, checking: true, problem: false });
    expect(glpEffective({ id: "ffffffffffffffff", alpha: 2 }, [vector], launch)).toEqual({ steered: false, auto: false, name: "", alpha: 0, missing: true, problem: true });
    expect(glpEffective({ alpha: 0.4 }, [vector], launch)).toEqual({ steered: true, auto: false, name: "Launch", alpha: 0.4, problem: false });
  });

  it("marks a broken listed entry as a problem", () => {
    expect(glpEffective("auto", [broken], launch).problem).toBe(true);
    expect(glpEffective({ id: vector.id!, alpha: 2 }, [vector, broken], launch).problem).toBe(true);
  });

  it("labels the chip with the strength, off, checking, or unavailable", () => {
    expect(glpLabel(glpEffective("auto", [], null))).toBe("GLP off");
    expect(glpLabel(glpEffective({ id: vector.id!, alpha: 1 }, [vector], launch))).toBe("GLP · α 1.0");
    expect(glpLabel(glpEffective({ id: "ffffffffffffffff", alpha: 1 }, [], null, false))).toBe("GLP …");
    expect(glpLabel(glpEffective({ id: "ffffffffffffffff", alpha: 1 }, [], null))).toBe("GLP unavailable");
  });
});

describe("GLP parsing", () => {
  it("maps the model's vector rows, keeping a broken entry and dropping rows without a name or path", () => {
    expect(
      parseGlpVectors([
        { id: vector.id, path: "/tmp/angry.gguf", name: "Angry", layers: 4, first_layer: 2, last_layer: 5, width: 8, alpha: 1.5, default: false, problem: null },
        { id: null, path: "/tmp/broken.gguf", name: "Broken", layers: 4, first_layer: 2, last_layer: 5, width: 8, alpha: 1, default: false, problem: "unreadable file" },
        { id: "x" },
        { name: "no path" },
      ]),
    ).toEqual([vector, broken]);
    expect(parseGlpVectors({ data: [] })).toEqual([]);
    expect(parseGlpVectors(undefined)).toEqual([]);
  });

  it("reads the default and the list from /props, and ignores a model without GLP", () => {
    expect(parsePropsGlp({ default: launchRow, vectors: [vectorRow] })).toEqual({ default: launch, vectors: [vector] });
    expect(parsePropsGlp({ default: null, vectors: [] })).toEqual({ default: null, vectors: [] });
    expect(parsePropsGlp(undefined)).toBeNull();
    expect(parsePropsGlp({ layers: 2 })).toBeNull();
  });

  it("reads the model, whether it is resident or loading, and a reload under way", () => {
    expect(
      parseGlpState({ model: "m/chat", key: "glp", takes_vectors: true, loaded: false, loading: true, default: launchRow, vectors: [vectorRow], reload: "reloading" }),
    ).toEqual({ model: "m/chat", key: "glp", takesVectors: true, loaded: false, loading: true, default: launch, vectors: [vector], reload: "reloading" });
    expect(parseGlpState({ model: "m/chat" })).toMatchObject({ loaded: false, loading: false, reload: "none" });
    expect(parseGlpState({})).toBeNull();
  });

  it("cleans a pasted path of its quotes and file prefix", () => {
    expect(glpPath(' "/tmp/a b.gguf" ')).toBe("/tmp/a b.gguf");
    expect(glpPath("file:///tmp/a.gguf")).toBe("/tmp/a.gguf");
    expect(glpPath("  /tmp/a.gguf  ")).toBe("/tmp/a.gguf");
    expect(glpPath(' "unbalanced')).toBe('"unbalanced');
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
  it("replaces the model's whole list and reads the reload", async () => {
    const calls: { method: string; body: unknown }[] = [];
    const fetch = async (_input: string | URL | Request, init: RequestInit = {}) => {
      calls.push({ method: init.method ?? "GET", body: init.body ? JSON.parse(String(init.body)) : undefined });
      return new Response(
        JSON.stringify({ model: "m/chat", key: "glp", takes_vectors: true, loaded: false, loading: true, default: launchRow, vectors: [vectorRow], reload: "reloading" }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };
    const client = new Client("http://host:1", { fetch });
    const state = await saveGlp(client, "m/chat", [{ path: "/tmp/angry.gguf", alpha: 1.5 }]);
    expect(state.reload).toBe("reloading");
    expect(state.loaded).toBe(false);
    expect(state.vectors).toEqual([vector]);
    expect(calls).toEqual([{ method: "POST", body: { model: "m/chat", vectors: [{ path: "/tmp/angry.gguf", alpha: 1.5 }] } }]);
  });

  it("reads a model's state, resident or not", async () => {
    const urls: string[] = [];
    const fetch = async (input: string | URL | Request) => {
      urls.push(String(input));
      return new Response(
        JSON.stringify({ model: "m/chat", key: "glp", takes_vectors: true, loaded: false, loading: false, default: launchRow, vectors: [vectorRow], reload: "none" }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };
    const client = new Client("http://host:1", { fetch });
    const state = await fetchGlp(client, "m/chat");
    expect(urls).toEqual(["http://host:1/v1/glp?model=m%2Fchat"]);
    expect(state).toMatchObject({ loaded: false, loading: false, default: launch, reload: "none" });
  });

  it("surfaces the server's refusal message", async () => {
    const fetch = async () =>
      new Response(JSON.stringify({ error: { message: "not a GLP vector" } }), { status: 400, headers: { "content-type": "application/json" } });
    const client = new Client("http://host:1", { fetch });
    await expect(saveGlp(client, "m/chat", [{ path: "/tmp/bad.gguf" }])).rejects.toThrow(/not a GLP vector/);
  });

  it("surfaces the server's refusal message on a chat request and keeps the field", async () => {
    let body: Record<string, unknown> | undefined;
    const fetch = async (_input: string | URL | Request, init: RequestInit = {}) => {
      body = JSON.parse(String(init.body));
      return new Response(JSON.stringify({ error: { message: "vector does not fit this model" } }), { status: 400, headers: { "content-type": "application/json" } });
    };
    const client = new Client("http://host:1", { fetch });
    await expect(chat(client, { model: "m", messages: [], glp: { id: vector.id!, alpha: 1 } }).next()).rejects.toThrow(/vector does not fit this model/);
    expect(body?.glp).toEqual({ id: vector.id, alpha: 1 });
  });
});
