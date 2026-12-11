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
const launchDefault = { id: "aaaaaaaaaaaaaaaa", name: "Launch", layers: 2, first_layer: 0, last_layer: 1, alpha: 1.2, hook: "resid" };
const launch = { id: "aaaaaaaaaaaaaaaa", path: "/tmp/launch.gguf", name: "Launch", layers: 2, first_layer: 0, last_layer: 1, width: 8, alpha: 1.2, default: true, problem: null };
const angry = { id: "0123456789abcdef", path: "/tmp/angry.gguf", name: "Angry", layers: 4, first_layer: 2, last_layer: 5, width: 8, alpha: 1.5, default: false, problem: null };
const broken = { id: null, path: "/tmp/broken.gguf", name: "Broken", layers: 4, first_layer: 2, last_layer: 5, width: 8, alpha: 1, default: false, problem: "unreadable file" };

async function open() {
  const details = ui!.q<HTMLDetailsElement>("details.chat-glp")!;
  details.open = true;
  details.dispatchEvent(new Event("toggle"));
  flushSync();
  await vi.waitFor(() => expect(ui!.app.connection.glpLoaded).toBe(true));
  // The popover reads the model's own list too, which `/props` does not carry for a model that is not resident.
  await vi.waitFor(() => expect(ui!.api.requests.filter((r) => r.path === "/v1/glp" && r.method === "GET").length).toBeGreaterThan(0));
  flushSync();
}

async function send() {
  await ui!.type("#chat-input", "hi");
  await ui!.click("#chat-send");
  await vi.waitFor(() => expect(ui!.app.chat.c.run).toBeUndefined());
  flushSync();
  return ui!.api.requests.filter((r) => r.path === "/v1/chat/completions").at(-1)!.body;
}

async function add(path: string) {
  const form = ui!.q<HTMLFormElement>(".glp-add")!;
  const input = form.querySelector("input")!;
  input.value = path;
  input.dispatchEvent(new Event("input", { bubbles: true }));
  flushSync();
  form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  flushSync();
}

const lastPost = () => ui!.api.requests.filter((r) => r.path === "/v1/glp" && r.method === "POST").at(-1)!.body;

describe("GLP control", () => {
  it("shows the model default as auto, turns steering off, and sends no field for auto", async () => {
    const api = mockApi();
    api.state.glp = [launch, angry];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await vi.waitFor(() => expect(ui!.app.connection.glpDefault).not.toBeNull());
    flushSync();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · α 1.2");
    expect(text(ui.q(".glp-name"))).toBe("Launch");
    expect(text(ui.q(".glp-auto"))).toBe("auto");
    expect(ui.q(".composer-glp")!.classList.contains("steered")).toBe(true);
    await open();
    expect(ui.qa(".glp-row").length).toBe(2);
    expect(text(ui.qa(".glp-row")[0])).toContain("default");
    await ui.click(".glp-toggle");
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP off");
    expect(ui.q(".composer-glp")!.classList.contains("steered")).toBe(false);
    // Off steers with nothing: the strength says so rather than claim a 0.
    expect(text(ui.q(".glp-alpha-value"))).toBe("");
    expect((await send()).glp).toBe(false);
    await ui.click(".glp-toggle");
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · α 1.2");
    expect(text(ui.q(".glp-auto"))).toBe("auto");
  });

  it("selects a vector and strength, and sends both", async () => {
    const api = mockApi();
    api.state.glp = [launch, angry];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await open();
    const radio = ui.qa(".glp-row")[1]!.querySelector("input")!;
    radio.checked = true;
    radio.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · α 1.5");
    expect(text(ui.q(".glp-name"))).toBe("Angry");
    expect(ui.q(".glp-auto")).toBeNull();
    const alpha = ui.q<HTMLInputElement>(".glp-alpha input")!;
    alpha.value = "2";
    alpha.dispatchEvent(new Event("input", { bubbles: true }));
    flushSync();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · α 2.0");
    expect((await send()).glp).toEqual({ id: angry.id, alpha: 2 });
  });

  it("marks a conversation naming an unavailable vector, and turns it off without showing its id", async () => {
    const api = mockApi();
    api.state.glp = [launch, angry];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await vi.waitFor(() => expect(ui!.app.connection.glpLoaded).toBe(true));
    ui.app.chat.c.active.settings.glp = { id: "ffffffffffffffff", alpha: 2 };
    flushSync();
    expect(ui.q(".composer-glp")!.classList.contains("problem")).toBe(true);
    expect(ui.q(".composer-glp")!.classList.contains("steered")).toBe(false);
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP unavailable");
    expect(ui.q(".glp-name")).toBeNull();
    expect(text(ui.q(".composer-glp"))).not.toContain("ffffffffffffffff");
    await open();
    expect(text(ui.q(".glp-error"))).toContain("not available for this model");
    const turnOff = [...ui.qa(".glp-section button")].find((b) => text(b) === "Turn steering off")!;
    await ui.click(turnOff);
    expect(ui.app.chat.c.active.settings.glp).toBe("off");
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP off");
  });

  it("marks a listed entry with a problem as amber and shows its reason", async () => {
    const api = mockApi();
    api.state.glp = [launch, broken];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await open();
    expect(ui.q(".composer-glp")!.classList.contains("problem")).toBe(true);
    const row = ui.qa(".glp-row")[1]!;
    expect(text(row)).toContain("unreadable file");
    expect(row.querySelector("input")!.disabled).toBe(true);
  });

  it("appends a vector, selects it, and posts the whole list", async () => {
    const api = mockApi();
    api.state.glp = [launch, angry];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await open();
    await add("/tmp/calm.gguf");
    await vi.waitFor(() => expect(ui!.qa(".glp-row").length).toBe(3));
    flushSync();
    expect(lastPost()).toEqual({
      model: "m/chat",
      vectors: [
        { path: launch.path, alpha: 1.2 },
        { path: angry.path, alpha: 1.5 },
        { path: "/tmp/calm.gguf" },
      ],
    });
    expect(text(ui.q(".glp-name"))).toBe("calm.gguf");
    const added = api.state.glp[2]!;
    expect((await send()).glp).toEqual({ id: added.id, alpha: 1 });
  });

  it("puts the first vector first, so it becomes the default and the conversation stays auto", async () => {
    const api = mockApi();
    ui = await mountApp({ api });
    await open();
    expect(text(ui.q(".glp-empty"))).toContain("No GLP vectors for this model.");
    await add("/tmp/calm.gguf");
    await vi.waitFor(() => expect(ui!.qa(".glp-row").length).toBe(1));
    flushSync();
    expect(lastPost()).toEqual({ model: "m/chat", vectors: [{ path: "/tmp/calm.gguf" }] });
    expect(text(ui.q(".glp-auto"))).toBe("auto");
    expect(text(ui.q(".glp-name"))).toBe("calm.gguf");
    expect((await send()).glp).toBeUndefined();
  });

  it("makes a non-default entry the default by sending the reordered list", async () => {
    const api = mockApi();
    api.state.glp = [launch, angry];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await open();
    const make = [...ui.qa(".glp-row")[1]!.querySelectorAll("button")].find((b) => text(b) === "Make default")!;
    await ui.click(make);
    await vi.waitFor(() => expect(ui!.app.connection.glpDefault?.name).toBe("Angry"));
    expect(lastPost()).toEqual({
      model: "m/chat",
      vectors: [
        { path: angry.path, alpha: 1.5 },
        { path: launch.path, alpha: 1.2 },
      ],
    });
    expect(text(ui.q(".glp-name"))).toBe("Angry");
    expect(text(ui.q(".glp-auto"))).toBe("auto");
  });

  it("removes a vector only after a confirm step, sending the list without it", async () => {
    const api = mockApi();
    api.state.glp = [launch, angry];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await open();
    await ui.click(ui.qa(".glp-row")[1]!.querySelector(".glp-remove")!);
    expect(text(ui.qa(".glp-row")[1])).toContain("Remove");
    const confirm = [...ui.qa(".glp-row")[1]!.querySelectorAll("button")].find((b) => text(b) === "Remove")!;
    await ui.click(confirm);
    await vi.waitFor(() => expect(ui!.qa(".glp-row").length).toBe(1));
    expect(lastPost()).toEqual({ model: "m/chat", vectors: [{ path: launch.path, alpha: 1.2 }] });
  });

  it("turning on with no vector focuses the add field without claiming steering", async () => {
    const api = mockApi();
    ui = await mountApp({ api });
    await open();
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP off");
    await ui.click(".glp-toggle");
    flushSync();
    expect(ui.q(".glp-add input")!.ownerDocument.activeElement).toBe(ui.q(".glp-add input"));
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP off");
    expect(ui.app.chat.c.active.settings.glp ?? "auto").toBe("auto");
  });

  it("shows the server's refusal as an alert", async () => {
    const api = mockApi();
    api.state.glp = [launch];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await open();
    api.state.glpError = "not a GLP vector";
    await add("/tmp/bad.gguf");
    await vi.waitFor(() => expect(text(ui!.q(".glp-error"))).toContain("not a GLP vector"));
  });

  it("says the model is reloading after a save that changed its default, and reads it again until it has loaded", async () => {
    vi.useFakeTimers();
    try {
      const api = mockApi();
      api.state.glp = [launch, angry];
      api.state.glpDefault = launchDefault;
      api.state.glpReload = "reloading";
      ui = await mountApp({ api });
      await open();
      const before = api.requests.filter((r) => r.path === "/props").length;
      const make = [...ui.qa(".glp-row")[1]!.querySelectorAll("button")].find((b) => text(b) === "Make default")!;
      await ui.click(make);
      await vi.waitFor(() => expect(text(ui!.q(".glp-notice"))).toBe("Saved. The model is reloading."));
      expect(text(ui.q(".glp-state"))).toBe("Reloading…");
      // The reload ends: the notice goes, the state is back on, and `/props` is read again for the resident model.
      api.state.glpReload = "none";
      await vi.advanceTimersByTimeAsync(2000);
      await vi.waitFor(() => expect(api.requests.filter((r) => r.path === "/props").length).toBeGreaterThan(before));
      expect(text(ui.q(".glp-notice"))).toBe("");
      expect(text(ui.q(".glp-state"))).toBe("On");
    } finally {
      vi.useRealTimers();
    }
  });

  it("says nothing after a save that changed no default", async () => {
    const api = mockApi();
    api.state.glp = [launch, angry];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await open();
    const remove = ui.qa(".glp-row")[1]!.querySelector(".glp-remove")!;
    await ui.click(remove);
    const confirm = [...ui.qa(".glp-row")[1]!.querySelectorAll("button")].find((b) => text(b) === "Remove")!;
    await ui.click(confirm);
    await vi.waitFor(() => expect(ui!.qa(".glp-row").length).toBe(1));
    expect(ui.q(".glp-notice")).toBeNull();
  });

  it("reads a model /props does not describe, so its default still shows as steering", async () => {
    const api = mockApi();
    api.state.glp = [launch, angry];
    api.state.glpDefault = launchDefault;
    api.state.glpResident = false;
    ui = await mountApp({ api });
    await vi.waitFor(() => expect(ui!.app.connection.glpLoaded).toBe(true));
    expect(ui.app.connection.glpDefault).toBeNull();
    await vi.waitFor(() => expect(text(ui!.q(".glp-name"))).toBe("Launch"));
    expect(ui.q(".composer-glp")!.classList.contains("steered")).toBe(true);
    expect(text(ui.q("#chat-glp-label"))).toBe("GLP · α 1.2");
    await open();
    expect(ui.qa(".glp-row").length).toBe(2);
  });

  it("starts a new conversation on the model default", async () => {
    const api = mockApi();
    api.state.glp = [launch, angry];
    api.state.glpDefault = launchDefault;
    ui = await mountApp({ api });
    await vi.waitFor(() => expect(ui!.app.connection.glpDefault).not.toBeNull());
    await send();
    ui.app.chat.c.create(ui.app.connection.active.url, "m/chat");
    flushSync();
    expect(ui.app.chat.c.active.settings.glp).toBe("auto");
    expect(text(ui.q(".glp-auto"))).toBe("auto");
  });
});
