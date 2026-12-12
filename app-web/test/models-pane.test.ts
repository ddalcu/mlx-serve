import { afterEach, describe, expect, it, vi } from "vitest";
import { chatModel, imageModel, mockApi, otherModel } from "./support/mock-api";
import { mountApp } from "./support/mount";

let ui: Awaited<ReturnType<typeof mountApp>> | undefined;
afterEach(() => ui?.unmount());
const text = (el: Element | null | undefined) => el?.textContent?.replace(/\s+/g, " ").trim() ?? "";
const rows = () => ui!.qa("#catalogue tbody tr").map((r) => [...r.children].slice(0, 2).map(text));

describe("Models pane", () => {
  it("lists the server's models with what each can do", async () => {
    ui = await mountApp({ hash: "#models", api: mockApi([chatModel, otherModel, imageModel]) });
    expect(rows()).toEqual([["m/chat", "Chat, Thinking, Vision"], ["m/other", "Chat"], ["m/flux", "Image"]]);
    expect(text(ui.q("#catalogue-server"))).toContain("This server");
  });

  it("filters by name and says when nothing matches", async () => {
    ui = await mountApp({ hash: "#models", api: mockApi([chatModel, otherModel, imageModel]) });
    await ui.type("#model-search", "FLUX");
    expect(rows()).toEqual([["m/flux", "Image"]]);
    await ui.type("#model-search", "nope");
    expect(text(ui.q("#catalogue h2"))).toBe("No models match your search");
  });

  it("Use selects a model for chat, and marks it", async () => {
    ui = await mountApp({ hash: "#models", api: mockApi([chatModel, otherModel]) });
    const useButtons = () => ui!.qa<HTMLButtonElement>('#catalogue tbody button[aria-label^="Select "]');
    const use = () => useButtons().map(text);
    expect(use()).toEqual(["Selected", "Use"]);
    await ui.click(useButtons()[1]!);
    expect(ui.app.connection.selectedModel).toBe("m/other");
    expect(use()).toEqual(["Use", "Selected"]);
  });

  it("opens Model Settings for an encoded org/name model id", async () => {
    const api = mockApi([otherModel]);
    ui = await mountApp({ hash: "#models", api });
    await ui.click('button[aria-label="Model settings: m/other"]');
    await vi.waitFor(() => expect(api.requests.some((r) => r.path === "/v1/models/m%2Fother/glp-settings")).toBe(true));
    await vi.waitFor(() => expect(text(ui.q('dialog[aria-label="Model Settings"]'))).toContain("No GLP vectors for this model."));
    expect(text(ui.q('dialog[aria-label="Model Settings"]'))).not.toContain("Invalid API route");
  });

  it("Refresh asks the server again", async () => {
    const api = mockApi([chatModel]);
    ui = await mountApp({ hash: "#models", api });
    const asked = () => api.requests.filter((r) => r.path === "/v1/models").length;
    const before = asked();
    await ui.click("#refresh-models");
    await vi.waitFor(() => expect(asked()).toBeGreaterThan(before));
    await vi.waitFor(() => expect(rows().length).toBe(1));
  });

  it("an empty server says so", async () => {
    ui = await mountApp({ hash: "#models", api: mockApi([]) });
    expect(text(ui.q("#catalogue h2"))).toBe("No models on this server");
  });
});
