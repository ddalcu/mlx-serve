<script lang="ts">
  import { onDestroy, onMount, untrack } from "svelte";
  import { getApp } from "../../lib/app.svelte";
  import { t } from "../../lib/i18n/i18n";
  import {
    fetchGlp,
    glpEffective,
    glpLabel,
    glpPath,
    saveGlp,
    type GlpChoice,
    type GlpEntry,
    type GlpState,
    type GlpVector,
  } from "../../lib/core/glp";

  const app = getApp();
  const chat = app.chat;
  const connection = app.connection;
  const session = $derived(chat.c.active);
  const choice = $derived(session.settings.glp ?? "auto");
  /** The model's own answer of `GET /v1/glp`, newer than `/props` and there for a model that is not resident. */
  let modelState = $state<GlpState | null>(null);
  const vectors = $derived(modelState?.vectors ?? connection.glpVectors);
  const modelDefault = $derived(modelState?.default ?? connection.glpDefault);
  const listed = $derived(modelState !== null || connection.glpLoaded);
  const takesVectors = $derived(modelState?.takesVectors ?? true);
  /** A default that changed is saved, and the model is loading again to take it. */
  const reloading = $derived(modelState?.reload === "reloading");
  const effective = $derived(glpEffective(choice, vectors, modelDefault, listed));
  const label = $derived(glpLabel(effective));
  const problem = $derived(effective.problem);
  const defaultSelected = $derived(
    choice === "auto" || (typeof choice === "object" && !("id" in choice)),
  );
  const names = (v: GlpVector) => typeof choice === "object" && "id" in choice && choice.id === v.id;
  const key = (v: GlpVector) => v.id ?? v.path;
  let open = $state(false);
  let adding = $state(false);
  let saving = $state(false);
  let error = $state("");
  let notice = $state("");
  let path = $state("");
  let confirming = $state("");
  let addInput: HTMLInputElement;
  let lastOn: GlpChoice = "auto";
  let alive = true;
  onDestroy(() => {
    alive = false;
  });

  function set(next: GlpChoice) {
    if (next !== "off") lastOn = next;
    session.settings.glp = next;
    void chat.c.save();
  }

  function toggle() {
    if (!listed || effective.checking) return;
    if (effective.steered) {
      set("off");
      return;
    }
    // An unavailable stored id is cleared by the next available choice, never restored blindly.
    if (!effective.missing && lastOn !== "off" && lastOn !== "auto") {
      set(lastOn);
      return;
    }
    if (modelDefault) {
      set("auto");
      return;
    }
    const first = vectors.find((v) => v.id);
    if (first) {
      set({ id: first.id!, alpha: first.alpha });
      return;
    }
    // Turning on needs a vector: offer the add field rather than claiming a state change.
    open = true;
    void Promise.resolve().then(() => addInput?.focus());
  }

  function setAlpha(value: number) {
    if (!Number.isFinite(value) || choice === "off") return;
    const alpha = Math.round(Math.min(4, Math.max(0, value)) * 10) / 10;
    if (choice === "auto" || (typeof choice === "object" && !("id" in choice))) {
      if (modelDefault && alpha === modelDefault.alpha) set("auto");
      else set({ alpha });
    } else if ("id" in choice) set({ id: choice.id, alpha });
  }

  function pick(vector: GlpVector) {
    if (!vector.id) return;
    if (vector.default) set("auto");
    else set({ id: vector.id, alpha: vector.alpha });
  }

  const entries = (list: GlpVector[]): GlpEntry[] =>
    list.map((v) => ({ path: v.path, alpha: v.alpha }));

  async function refresh() {
    const model = session.model;
    try {
      const next = await fetchGlp(chat.client(), model);
      if (alive && model === session.model) modelState = next;
    } catch {
      // `/props` still says what it knows of a resident model.
    }
  }

  /** Reads the model again until the reload a save started has ended (a long reply may hold the old default). */
  async function settle() {
    for (let i = 0; i < 450 && alive && modelState?.reload === "reloading"; i++) {
      await new Promise((resolve) => setTimeout(resolve, 2000));
      if (!alive) return;
      await refresh();
    }
    if (alive) {
      notice = "";
      void connection.refreshInfo();
    }
  }

  async function saveList(list: GlpEntry[], after?: (saved: GlpState) => GlpChoice) {
    if (saving) return;
    saving = true;
    error = "";
    notice = "";
    try {
      const saved = await saveGlp(chat.client(), session.model, list);
      modelState = saved;
      if (after) set(after(saved));
      if (saved.reload === "reloading") {
        notice = t("Saved. The model is reloading.");
        void settle();
      } else void connection.refreshInfo();
    } catch (e) {
      error = e instanceof Error ? e.message : t("Could not save the GLP list.");
    } finally {
      saving = false;
    }
  }

  async function add() {
    const file = glpPath(path);
    if (!file || saving) return;
    adding = true;
    await saveList([...entries(vectors), { path: file }], (saved) => {
      const added = saved.vectors.find((v) => v.path === file) ?? saved.vectors.at(-1);
      return added?.id ? (added.default ? "auto" : { id: added.id, alpha: added.alpha }) : "auto";
    });
    if (!error) path = "";
    adding = false;
  }

  async function makeDefault(vector: GlpVector) {
    await saveList(entries([vector, ...vectors.filter((v) => v !== vector)]));
  }

  async function remove(vector: GlpVector) {
    confirming = "";
    await saveList(entries(vectors.filter((v) => v !== vector)), () =>
      typeof choice === "object" && "id" in choice && choice.id === vector.id ? "auto" : choice,
    );
  }

  onMount(() => void refresh());
  $effect(() => {
    if (open) untrack(() => void refresh());
  });
  $effect(() => {
    session.model;
    untrack(() => {
      modelState = null;
      lastOn = choice === "off" ? "auto" : choice;
      error = "";
      notice = "";
      confirming = "";
      void refresh();
    });
  });
</script>

<details class="chat-glp" bind:open>
  <summary class="composer-glp" class:steered={effective.steered} class:problem aria-label={label} title={label}>
    <span class="glp-dot" aria-hidden="true"></span>
    {#if effective.steered}
      <span id="chat-glp-label">{label}</span>
      <span class="glp-name">{effective.name}</span>
      {#if effective.auto}<span class="glp-auto">{t("auto")}</span>{/if}
    {:else}
      <span id="chat-glp-label">{label}</span>
    {/if}
  </summary>
  <div class="glp-popover">
    <div class="glp-head">
      <span>{t("Steering")}</span>
      <span class="glp-state">{reloading ? t("Reloading…") : effective.checking ? t("Checking…") : effective.steered ? t("On") : t("Off")}</span>
      <button
        type="button"
        class="glp-toggle"
        role="switch"
        aria-checked={effective.steered}
        aria-label={t("GLP steering")}
        disabled={!listed || effective.checking || !takesVectors}
        onclick={toggle}
      ></button>
    </div>
    <div class="glp-alpha">
      <span>{t("Strength")}</span>
      <input
        type="range"
        min="0"
        max="4"
        step="0.1"
        value={effective.steered ? effective.alpha : 0}
        disabled={!effective.steered}
        aria-label={t("GLP strength")}
        oninput={(e) => setAlpha(Number(e.currentTarget.value))}
      />
      <span class="glp-alpha-value">{effective.steered ? effective.alpha.toFixed(1) : ""}</span>
    </div>
    <p class="glp-caption">{t("0 is the model without steering")}</p>
    <div class="glp-section">
      <span class="glp-section-title">{t("Vectors for this model")}</span>
      <p class="glp-caption">{t("The first is the model's default. Pick one for this conversation.")}</p>
      {#each vectors as vector (key(vector))}
        <div class="glp-row">
          <input
            type="radio"
            name="glp-vector"
            checked={vector.default ? defaultSelected : names(vector)}
            disabled={!vector.id}
            onchange={() => pick(vector)}
          />
          <span class="glp-row-name">
            <span class="glp-row-title">{vector.name}</span>
            {#if vector.default}<span class="glp-badge">{t("default")}</span>{/if}
          </span>
          <span class="glp-row-meta">{t("layers %@..%@", [vector.firstLayer, vector.lastLayer])}</span>
          {#if vector.problem || !vector.id}
            <span class="glp-row-problem">{vector.problem ?? t("unloaded")}</span>
          {/if}
          {#if !vector.default && vector.id}
            <button type="button" class="glp-row-action" onclick={() => void makeDefault(vector)}>{t("Make default")}</button>
          {/if}
          {#if confirming === key(vector)}
            <button type="button" class="glp-row-action" onclick={() => void remove(vector)}>{t("Remove")}</button>
            <button type="button" class="glp-row-action" onclick={() => (confirming = "")}>{t("Cancel")}</button>
          {:else}
            <button
              type="button"
              class="glp-row-action glp-remove"
              aria-label={t("Remove %@", [vector.name])}
              onclick={() => (confirming = key(vector))}>×</button
            >
          {/if}
        </div>
      {/each}
      {#if !listed}
        <p class="glp-empty">{t("Loading…")}</p>
      {:else if !takesVectors}
        <p class="glp-empty">{t("This model does not take GLP vectors.")}</p>
      {:else if !vectors.length}
        <p class="glp-empty">{t("No GLP vectors for this model.")}</p>
      {/if}
      {#if effective.missing}
        <p class="glp-error" role="alert">{t("This conversation uses a GLP vector that is not available for this model. Choose another, or turn steering off.")}</p>
        <button type="button" class="glp-row-action" onclick={() => set("off")}>{t("Turn steering off")}</button>
      {/if}
    </div>
    {#if takesVectors}
      <form
        class="glp-add"
        onsubmit={(event) => {
          event.preventDefault();
          void add();
        }}
      >
        <input type="text" placeholder={t("/absolute/path/vector.gguf")} bind:value={path} bind:this={addInput} aria-label={t("GLP vector path")} />
        <button type="submit" disabled={adding || saving || !glpPath(path)}>{t("Add")}</button>
      </form>
    {/if}
    {#if notice}<p class="glp-notice" role="status">{notice}</p>{/if}
    {#if error}<p class="glp-error" role="alert">{error}</p>{/if}
    <p class="glp-help">
      {t("GLP steers at inference without touching the weights.")}
      <a href="https://weightle.ss" target="_blank" rel="noopener noreferrer">{t("More information about GLP direction steering on weightle.ss")}</a>
    </p>
  </div>
</details>
