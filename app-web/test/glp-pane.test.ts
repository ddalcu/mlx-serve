import { flushSync } from "svelte";
import { afterEach, describe, expect, it, vi } from "vitest";
import { mockApi } from "./support/mock-api";
import { mountApp } from "./support/mount";

let ui: Awaited<ReturnType<typeof mountApp>> | undefined;
afterEach(() => {
  ui?.unmount();
  vi.unstubAllGlobals();
});

const text = (el: Element | null | undefined) => el?.textContent?.replace(/\s+/g, " ").trim() ?? "";
const launch = { name: "Launch", layers: 2, first_layer: 0, last_layer: 1, alpha: 1.2, hook: "resid" };
const angry = { id: "0123456789abcdef", name: "Angry", layers: 4, first_layer: 2, last_layer: 5, width: 8, alpha_default: 1.5, base_model: "m/chat", hook: "resid", launch: false };

async function open() {
  const details = ui!.q<HTMLDetailsElement>("details.chat-glp")!;
  details.open = true;
  details.dispatchEvent(new Event("toggle"));
  flushSync();
}

async function send() {
  await ui!.type("#chat-input", "hi");
  await ui!.click("#chat-send");
  await vi.waitFor(() => expect(ui!.app.chat.c.run).toBeUndefined());
  flushSync();
  return ui!.api.requests.filter((r) => r.path === "/v1/chat/completions").at(-1)!.body;
}

describe("GLP control", () => {
  it("shows the launch default as auto, lists it with the vectors, and turns steering off for the request", async () => {
    const api = mockApi();
    api.state.props = { glp: launch };
    api.state.glp = [angry];
    ui = await mountApp({ api });
    await vi.waitFor(() => expect(ui!.app.connection.glpDefault).not.toBeNull());
    flushSync();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · Launch · α 1.2");
    expect(text(ui.q(".glp-auto"))).toBe("auto");
    await open();
    await vi.waitFor(() => expect(ui!.qa(".glp-row").length).toBe(2));
    expect(text(ui.qa(".glp-row")[0])).toContain("Server default");
    expect(text(ui.qa(".glp-row")[1])).toContain("Angry");
    await ui.click(".glp-toggle");
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP off");
    // Off steers with nothing: the strength field says so rather than claim a 0.
    expect(ui.q<HTMLInputElement>(".glp-alpha input")!.value).toBe("");
    expect((await send()).glp).toBe(false);
    await ui.click(".glp-toggle");
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · Launch · α 1.2");
  });

  it("lists the launch's vector once: its row is the server default, and picking it sends no field", async () => {
    const api = mockApi();
    const listed = { id: "aaaaaaaaaaaaaaaa", name: "Launch", layers: 2, first_layer: 0, last_layer: 1, width: 8, alpha_default: 1.2, base_model: "m/chat", hook: "resid", launch: true };
    api.state.props = { glp: launch };
    api.state.glp = [listed, angry];
    ui = await mountApp({ api });
    await vi.waitFor(() => expect(ui!.app.connection.glpDefault).not.toBeNull());
    await open();
    await vi.waitFor(() => expect(ui!.qa(".glp-row").length).toBe(2));
    expect(text(ui.qa(".glp-row")[0])).toContain("Launch");
    expect(text(ui.qa(".glp-row")[0])).toContain("launch");
    expect(ui.qa(".glp-row").map((r) => text(r)).join("|")).not.toContain("Server default");
    // Another vector, then the launch's row again: the server default, which sends no field.
    const other = ui.qa(".glp-row")[1]!.querySelector("input")!;
    other.checked = true;
    other.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · Angry · α 1.5");
    const back = ui.qa(".glp-row")[0]!.querySelector("input")!;
    back.checked = true;
    back.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · Launch · α 1.2");
    expect(text(ui.q(".glp-auto"))).toBe("auto");
    expect((await send()).glp).toBeUndefined();
    // The launch's own strength is the server default again; another strength leaves it, and its row is the way back.
    const alpha = ui.q<HTMLInputElement>(".glp-alpha input")!;
    alpha.value = "2";
    alpha.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · Launch · α 2.0");
    expect(ui.q(".glp-auto")).toBeNull();
    expect((await send()).glp).toEqual({ alpha: 2 });
    alpha.value = "1.2";
    alpha.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    expect(text(ui.q(".glp-auto"))).toBe("auto");
    alpha.value = "0.4";
    alpha.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    expect(ui.q(".glp-auto")).toBeNull();
    await ui.click(".glp-row input");
    expect(text(ui.q(".glp-auto"))).toBe("auto");
    expect((await send()).glp).toBeUndefined();
  });

  it("selects a vector and strength, and sends both", async () => {
    const api = mockApi();
    api.state.glp = [angry];
    ui = await mountApp({ api });
    await open();
    await vi.waitFor(() => expect(ui!.qa(".glp-row").length).toBe(1));
    const radio = ui.qa(".glp-row")[0]!.querySelector("input")!;
    radio.checked = true;
    radio.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · Angry · α 1.5");
    const alpha = ui.q<HTMLInputElement>(".glp-alpha input")!;
    alpha.value = "2";
    alpha.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · Angry · α 2.0");
    expect((await send()).glp).toEqual({ id: angry.id, alpha: 2 });
  });

  it("adds a vector by path, refreshes the list and selects it; a refusal shows the server's message", async () => {
    const api = mockApi();
    ui = await mountApp({ api });
    await open();
    await vi.waitFor(() => expect(text(ui!.q(".glp-empty"))).toContain("No GLP vectors"));
    api.state.glpError = "not a GLP vector";
    const form = ui.q<HTMLFormElement>(".glp-add")!;
    const input = form.querySelector("input")!;
    input.value = "/tmp/bad.gguf";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    flushSync();
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() => expect(text(ui!.q(".glp-error"))).toContain("not a GLP vector"));
    api.state.glpError = null;
    input.value = "/tmp/calm.gguf";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    flushSync();
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() => expect(ui!.qa(".glp-row").length).toBe(1));
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · calm.gguf · α 1.0");
    const added = api.state.glp[0] as { id: string };
    expect((await send()).glp).toEqual({ id: added.id, alpha: 1 });
  });
});
