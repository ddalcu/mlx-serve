import { flushSync } from "svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AudioWorkspace } from "../src/lib/state/audio-workspace.svelte";
import { chatModel, mockApi, musicModel, soundModel, speechModel, yue2Model } from "./support/mock-api";
import { mountApp } from "./support/mount";

let ui: Awaited<ReturnType<typeof mountApp>> | undefined;
beforeEach(() => localStorage.clear());
afterEach(() => ui?.unmount());
const text = (el: Element | null | undefined) => el?.textContent?.replace(/\s+/g, " ").trim() ?? "";

async function audioPane(models: object[] = [speechModel, musicModel, soundModel, chatModel]) {
  const api = mockApi(models);
  ui = await mountApp({ hash: "#audio", api });
  await vi.waitFor(() => expect(ui!.app.audio.ready && ui!.app.audio.d.model !== "").toBe(true));
  flushSync();
  return { ui, api };
}
const generate = () => ui!.q<HTMLButtonElement>("#audio-generate")!;
const posts = (api: ReturnType<typeof mockApi>) => api.requests.filter((r) => r.path.startsWith("/v1/audio/"));
const saved = () => [...ui!.library.items.values()].filter((i) => i.type !== "chat");
const tab = async (name: string) => ui!.click(ui!.qa<HTMLButtonElement>(".audio-tabs button").find((b) => text(b) === name)!);

describe("Audio pane", () => {
  it("starts on Voice with the speech model and waits for text", async () => {
    const { ui } = await audioPane();
    expect(ui.qa(".audio-tabs button").map((b) => [text(b), b.getAttribute("aria-pressed")])).toEqual([["Voice", "true"], ["Music", "false"], ["Sound Effects", "false"]]);
    expect(ui.app.audio.d.model).toBe("m/kokoro");
    expect(generate().disabled).toBe(true);
    expect(text(ui.q("#audio-validation"))).toBe("Enter text to be generated.");
    await ui.type("#audio-prompt", "Hello there");
    expect(generate().disabled).toBe(false);
  });

  it("lists saved voice clips by day in the Modern history, and a row brings one back", async () => {
    const { ui } = await audioPane();
    await ui.type("#audio-prompt", "Hello there. How are you?");
    await ui.click(generate());
    await vi.waitFor(() => expect(ui.q("#audio-result")).not.toBeNull());
    await ui.click(ui.q<HTMLButtonElement>("#audio-gallery-toggle")!);
    await vi.waitFor(() => expect(text(ui.q("#audio-gallery .modern-row"))).toContain("Hello there"));
    expect(text(ui.q("#audio-gallery"))).toContain("Today");
    await ui.click(ui.q<HTMLButtonElement>("#audio-gallery .modern-row button")!);
    await vi.waitFor(() => expect(ui.q("#audio-result")).not.toBeNull());
  });

  it("speaks the text, offers the audio and saves it as speech", async () => {
    const { ui, api } = await audioPane();
    await ui.type("#audio-prompt", "Hello there");
    await ui.click(generate());
    await vi.waitFor(() => expect(ui.q("#audio-result")).not.toBeNull());
    expect(posts(api)[0]).toMatchObject({ path: "/v1/audio/speech", body: { model: "m/kokoro", input: "Hello there", voice: "af_heart", speed: 1, stream: true } });
    expect(ui.q<HTMLAudioElement>("#audio-result")!.src).toMatch(/^blob:/);
    expect(text(ui.q(".audio-file"))).toContain("kokoro.wav");
    await vi.waitFor(() => expect(saved().map((i) => [i.type, i.model, i.prompt])).toEqual([["speech", "m/kokoro", "Hello there"]]));
  });

  it("shows a failure as text and keeps the text to retry", async () => {
    const { ui, api } = await audioPane();
    api.failures.push({ status: 500, error: "no <i>voice</i> loaded" });
    await ui.type("#audio-prompt", "Hello there");
    await ui.click(generate());
    await vi.waitFor(() => expect(text(ui.q("#audio-preview h2"))).toBe("Failed"));
    expect(text(ui.q("#audio-preview .empty-state p"))).toContain("no <i>voice</i> loaded");
    expect(ui.q("#audio-preview i")).toBeNull();
    expect(ui.q<HTMLTextAreaElement>("#audio-prompt")!.value).toBe("Hello there");
  });

  it("Music needs lyrics or Instrumental for models that sing, and sends its own route", async () => {
    const { ui, api } = await audioPane();
    await tab("Music");
    expect(ui.app.audio.tab).toBe("music");
    expect(ui.app.audio.d.model).toBe("m/ace");
    await ui.type("#audio-prompt", "upbeat synthwave");
    await ui.type("input[name=seed]", "3");
    expect(generate().disabled).toBe(false);
    await ui.click(generate());
    await vi.waitFor(() => expect(saved().map((i) => i.type)).toEqual(["music"]));
    expect(posts(api)[0]).toMatchObject({ path: "/v1/audio/music-generations", body: { model: "m/ace", prompt: "upbeat synthwave", duration_seconds: 60, seed: 3, response_format: "wav", stream: true } });
    // The finished song goes on the Modern deck, titled from its prompt, and into today's history.
    await vi.waitFor(() => expect(ui.app.audio.player.loaded?.prompt).toBe("upbeat synthwave"));
    await vi.waitFor(() => expect(ui.app.audio.player.active).toBe(true));
    expect(ui.q("#audio-result")).toBeNull();
    expect(text(ui.q("#modern-deck .modern-title"))).toBe("Upbeat synthwave");
    await vi.waitFor(() => expect(ui.app.audio.player.known(ui.app.audio.player.loaded)?.seconds).toBeGreaterThan(0));
    expect(ui.q<HTMLInputElement>("#modern-deck .modern-seek-input")!.disabled).toBe(false);
    expect(text(ui.q("#modern-deck .modern-detail"))).toContain("ace");
    await vi.waitFor(() => expect(text(ui.q("#music-history"))).toContain("Today"));
    expect(text(ui.q("#music-history .modern-row"))).toContain("Upbeat synthwave");
    // The playlist key hides the history.
    await ui.click(ui.q<HTMLButtonElement>("#modern-deck [aria-label=Playlist]")!);
    expect(ui.q("#music-history")).toBeNull();
  });

  it("leaving Music during playlist refresh prevents late autoplay", async () => {
    const { ui } = await audioPane();
    await tab("Music");
    const ws = ui.app.audio;
    await ui.type("#audio-prompt", "radio check");
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const refresh = vi.spyOn(ws.player, "refresh").mockImplementationOnce(() => gate);
    const run = ws.generate();
    await vi.waitFor(() => expect(refresh).toHaveBeenCalled());
    ws.leave();
    release();
    await run;
    expect(ws.player.active).toBe(false);
  });

  it("keeps a song that finishes after leaving, without starting it in another pane", async () => {
    const { ui } = await audioPane();
    await tab("Music");
    await ui.type("#audio-prompt", "late result");
    const ws = ui.app.audio;
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const request = ws.c.request;
    ws.c.request = async (...args) => {
      await gate;
      return request(...args);
    };
    const run = ws.generate();
    ws.leave();
    release();
    await run;
    expect(ws.c.phase).toBe("completed");
    expect(ws.player.active).toBe(false);
  });

  it("removes the previous server's loaded track after switching servers", async () => {
    const { ui } = await audioPane();
    await tab("Music");
    await ui.type("#audio-prompt", "private to server one");
    const ws = ui.app.audio;
    await ws.generate();
    expect(ws.player.loaded?.prompt).toBe("private to server one");
    const connection = ui.app.connection;
    connection.select(connection.add({ name: "Other", url: "http://127.0.0.1:1" }));
    ws.connectionChanged();
    expect(ws.player.active).toBe(false);
    expect(ws.player.loaded).toBeNull();
    expect(ws.player.tracks).toHaveLength(0);
  });

  it("keeps the MLX-Amp look one setting away", async () => {
    const { ui } = await audioPane();
    ui.app.prefs.set("audioPlayer", "mlxAmp");
    await tab("Music");
    expect(ui.q("#modern-deck")).toBeNull();
    expect(ui.q(".amp-playlist")).not.toBeNull();
    expect(ui.q("#amp-radio")).not.toBeNull();
  });

  it("Sound Effects sends duration, steps and a seed to its own route", async () => {
    const { ui, api } = await audioPane();
    await tab("Sound Effects");
    expect(ui.app.audio.d.model).toBe("m/sat");
    await ui.type("#audio-prompt", "rain on a window");
    await ui.type("input[name=seed]", "9");
    await ui.click(generate());
    await vi.waitFor(() => expect(ui.q("#audio-result")).not.toBeNull());
    expect(posts(api)[0]).toMatchObject({ path: "/v1/audio/sound-generations", body: { model: "m/sat", prompt: "rain on a window", duration_seconds: 10, steps: 8, seed: 9, stream: true } });
    await vi.waitFor(() => expect(saved().map((i) => i.type)).toEqual(["sound"]));
  });

  it("keeps a separate draft for each tab", async () => {
    const { ui } = await audioPane();
    await ui.type("#audio-prompt", "spoken words");
    await tab("Music");
    expect(ui.q<HTMLTextAreaElement>("#audio-prompt")!.value).toBe("");
    await ui.type("#audio-prompt", "a style");
    await tab("Voice");
    expect(ui.q<HTMLTextAreaElement>("#audio-prompt")!.value).toBe("spoken words");
  });

  it("restores drafts, tab and all, in the next session", async () => {
    const { ui } = await audioPane();
    await ui.type("#audio-prompt", "spoken words");
    await tab("Music");
    await ui.type("#audio-prompt", "a style");
    ui.app.audio.flush();
    const later = new AudioWorkspace(ui.app.connection, ui.library.asLibrary, ui.app.audio.drafts);
    await vi.waitFor(async () => {
      await later.init();
      expect(later.tab).toBe("music");
      expect(later.panes.voice.d.prompt).toBe("spoken words");
      expect(later.panes.music.d.prompt).toBe("a style");
    });
  });

  it("YuE2 offers a score and an auto length instead of Instrumental, tempo and key", async () => {
    const { ui, api } = await audioPane([speechModel, yue2Model, chatModel]);
    await tab("Music");
    expect(ui.app.audio.d.model).toBe("m/yue2");
    expect(ui.q("input[name=instrumental]")).toBeNull();
    expect(ui.q("input[name=bpm]")).toBeNull();
    expect(ui.q("input[name=duration]")).toBeNull();
    expect(ui.q<HTMLInputElement>("input[name=autoLength]")!.checked).toBe(true);
    await ui.type("#audio-prompt", "English, indie pop");
    expect(text(ui.q("#audio-validation"))).toBe("This model requires lyrics.");
    await ui.type("#audio-lyrics", "[Verse]\nla la");
    await ui.click(generate());
    await vi.waitFor(() => expect(saved().map((i) => i.type)).toEqual(["music"]));
    expect(posts(api)[0]!.body).toMatchObject({ prompt: "English, indie pop", lyrics: "[Verse]\nla la", cot: "full", steps: 32 });
    expect(posts(api)[0]!.body).not.toHaveProperty("duration_seconds");
    // The score the song came from can be brought back to edit and render again.
    await ui.click(ui.qa<HTMLButtonElement>("button").find((b) => text(b) === "Use last score")!);
    expect(ui.q<HTMLTextAreaElement>("#audio-score")!.value).toBe("X:1\nK:C\nCDEF|");
    await ui.click(ui.q<HTMLInputElement>("input[name=autoLength]")!);
    expect(ui.q("input[name=duration]")).not.toBeNull();
  });

  it("a cancelled radio request cannot clear the next station's progress", async () => {
    const { ui } = await audioPane([speechModel, musicModel]);
    await tab("Music");
    const { c, radio } = ui.app.audio;
    const finish: (() => void)[] = [];
    c.request = async (_client, _path, _body, options) => {
      options?.onProgress?.({ step: 1, total: 4 });
      await new Promise<void>((resolve) => finish.push(resolve));
      return { blob: new Blob(), elapsedMs: 1, wireBytes: 1 };
    };
    try {
      radio.start("old");
      await vi.waitFor(() => expect(finish).toHaveLength(1));
      radio.stop();
      radio.start("new");
      await vi.waitFor(() => expect(finish).toHaveLength(2));
      expect(radio.progress).toBe(0.25);
      finish[0]!();
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(radio.progress).toBe(0.25);
    } finally {
      radio.stop();
      finish.forEach((resolve) => resolve());
    }
  });

  it("AI Radio writes each track's prompt with the chat model, plays it, and locks the form until stopped", async () => {
    const { ui, api } = await audioPane();
    await tab("Music");
    api.replies.push({ content: "dusty lo-fi, warm Rhodes, soft drums" });
    await ui.type("#deck-radio-theme", "mellow lo-fi for coding");
    await ui.click(ui.q<HTMLButtonElement>("#deck-radio")!);
    expect(ui.app.audio.radio.on).toBe(true);
    expect(ui.q<HTMLFieldSetElement>("#audio-fields")!.disabled).toBe(true);
    await vi.waitFor(() => expect(posts(api)[0]?.body.prompt).toBe("dusty lo-fi, warm Rhodes, soft drums"));
    const chat = api.requests.find((r) => r.path === "/v1/chat/completions")!;
    expect(chat.body.messages[1].content).toContain("mellow lo-fi for coding");
    expect(posts(api)[0]!.body).toMatchObject({ instrumental: true });
    await vi.waitFor(() => expect(ui.app.audio.player.loaded?.prompt).toBe("dusty lo-fi, warm Rhodes, soft drums"));
    await vi.waitFor(() => expect(ui.app.audio.player.active).toBe(true));
    // The deck's keys that pick a track lock while the radio plays; the strip says what it is doing.
    expect(ui.q<HTMLButtonElement>("#modern-deck [aria-label=Shuffle]")!.disabled).toBe(true);
    expect(ui.q("#deck-radio-strip")).not.toBeNull();
    await ui.click(ui.q<HTMLButtonElement>("#deck-radio")!);
    await ui.click(ui.q<HTMLButtonElement>("#audio-stop-radio")!);
    expect(ui.app.audio.radio.on).toBe(false);
    expect(ui.q<HTMLFieldSetElement>("#audio-fields")!.disabled).toBe(false);
    expect(ui.app.audio.radioTheme).toBe("mellow lo-fi for coding");
  });
});
