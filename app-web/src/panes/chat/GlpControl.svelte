<script lang="ts">
  import { onMount, untrack } from "svelte";
  import Icon from "../../components/Icon.svelte";
  import { getApp } from "../../lib/app.svelte";
  import { t } from "../../lib/i18n/i18n";
  import {
    addGlp,
    glpEffective,
    glpLabel,
    listGlp,
    type GlpChoice,
    type GlpVector,
  } from "../../lib/core/glp";

  const app = getApp();
  const chat = app.chat;
  const connection = app.connection;
  const session = $derived(chat.c.active);
  const choice = $derived(session.settings.glp ?? "auto");
  let vectors = $state<GlpVector[]>([]);
  /// Whether the server's list was read: only then may a stored id be called unloaded.
  let listed = $state(false);
  const effective = $derived(glpEffective(choice, vectors, connection.glpDefault, listed));
  const label = $derived(glpLabel(effective));
  const defaultSelected = $derived(
    choice === "auto" || (typeof choice === "object" && !("id" in choice)),
  );
  /// Once the list names the launch's vector, its row IS the server default: one row, not two.
  const launchListed = $derived(vectors.some((v) => v.launch));
  const names = (v: GlpVector) => typeof choice === "object" && "id" in choice && choice.id === v.id;
  let open = $state(false);
  let loading = $state(false);
  let adding = $state(false);
  let error = $state("");
  let path = $state("");
  let lastOn: GlpChoice = "auto";

  async function refresh() {
    loading = true;
    error = "";
    try {
      vectors = await listGlp(chat.client());
      listed = true;
    } catch (e) {
      error = e instanceof Error ? e.message : t("Could not read GLP vectors.");
    } finally {
      loading = false;
    }
  }

  function set(next: GlpChoice) {
    if (next !== "off") lastOn = next;
    session.settings.glp = next;
    void chat.c.save();
  }

  function toggle() {
    if (effective.steered) {
      set("off");
      return;
    }
    if (lastOn !== "off" && lastOn !== "auto") {
      set(lastOn);
      return;
    }
    if (connection.glpDefault) {
      set("auto");
      return;
    }
    const first = vectors[0];
    if (first) set({ id: first.id, alpha: first.alphaDefault });
    else set("auto");
  }

  function setAlpha(value: number) {
    if (!Number.isFinite(value) || choice === "off") return;
    const alpha = Math.round(Math.min(4, Math.max(0, value)) * 10) / 10;
    if (choice === "auto") {
      if (connection.glpDefault && alpha === connection.glpDefault.alpha) set("auto");
      else set({ alpha });
    } else if ("id" in choice) set({ id: choice.id, alpha });
    else if (connection.glpDefault && alpha === connection.glpDefault.alpha) set("auto");
    else set({ alpha });
  }

  async function add() {
    const file = path.trim();
    if (!file || adding) return;
    adding = true;
    error = "";
    try {
      const vector = await addGlp(chat.client(), file);
      path = "";
      await refresh();
      set({ id: vector.id, alpha: vector.alphaDefault });
    } catch (e) {
      error = e instanceof Error ? e.message : t("Could not add the vector.");
    } finally {
      adding = false;
    }
  }

  onMount(() => void refresh());
  $effect(() => {
    if (open) untrack(() => void refresh());
  });
  $effect(() => {
    session.id;
    untrack(() => {
      lastOn = choice === "off" ? "auto" : choice;
    });
  });
</script>

<details class="chat-glp" bind:open>
  <summary class="composer-glp" class:steered={effective.steered} aria-label={t("GLP steering")} title={label}>
    <Icon name="layers" />
    <span id="chat-glp-label">{label}</span>
    {#if effective.auto}<span class="glp-auto">{t("auto")}</span>{/if}
  </summary>
  <div class="glp-popover">
    <div class="glp-head">
      <span>{t("GLP steering")}</span>
      <button type="button" class="glp-toggle" role="switch" aria-checked={effective.steered} onclick={toggle}>
        {effective.steered ? t("On") : t("Off")}
      </button>
    </div>
    {#if connection.glpDefault && !launchListed}
      <label class="glp-row">
        <input type="radio" name="glp-vector" checked={defaultSelected} onchange={() => set("auto")} />
        <span class="glp-row-name">{t("Server default")}</span>
        <span class="glp-row-meta">{connection.glpDefault.layers} · {connection.glpDefault.firstLayer}..{connection.glpDefault.lastLayer}</span>
      </label>
    {/if}
    {#each vectors as vector (vector.id)}
      <label class="glp-row">
        <input
          type="radio"
          name="glp-vector"
          checked={names(vector) || (vector.launch && defaultSelected)}
          onclick={vector.launch ? () => set("auto") : undefined}
          onchange={() => set(vector.launch ? "auto" : { id: vector.id, alpha: vector.alphaDefault })}
        />
        <span class="glp-row-name">
          <span class="glp-row-title">{vector.name}</span>
          {#if vector.launch}<span class="glp-badge">{t("launch")}</span>{/if}
        </span>
        <span class="glp-row-meta">{vector.layers} · {vector.firstLayer}..{vector.lastLayer}</span>
      </label>
    {/each}
    {#if loading}
      <p class="glp-empty">{t("Loading…")}</p>
    {:else if !connection.glpDefault && !vectors.length}
      <p class="glp-empty">{t("No GLP vectors on this server.")}</p>
    {/if}
    {#if effective.missing}
      <p class="glp-error" role="alert">{t("The vector this chat names is not loaded on this server. Pick another, or turn steering off.")}</p>
    {/if}
    <div class="glp-alpha">
      <span>{t("Strength")}</span>
      <button type="button" onclick={() => setAlpha(effective.alpha - 0.1)} disabled={!effective.steered} aria-label={t("Lower strength")}>−</button>
      <input
        type="number"
        min="0"
        max="4"
        step="0.1"
        value={effective.steered ? effective.alpha.toFixed(1) : ""}
        disabled={!effective.steered}
        aria-label={t("GLP strength")}
        onchange={(e) => setAlpha(Number(e.currentTarget.value))}
      />
      <button type="button" onclick={() => setAlpha(effective.alpha + 0.1)} disabled={!effective.steered} aria-label={t("Raise strength")}>+</button>
    </div>
    <form
      class="glp-add"
      onsubmit={(event) => {
        event.preventDefault();
        void add();
      }}
    >
      <input type="text" placeholder={t("/absolute/path/vector.gguf")} bind:value={path} aria-label={t("GLP vector path")} />
      <button type="submit" disabled={adding || !path.trim()}>{t("Add")}</button>
    </form>
    {#if error}<p class="glp-error" role="alert">{error}</p>{/if}
    <p class="glp-help">
      {t("GLP direction steering changes the model’s behaviour at inference; the weights are untouched.")}
      <a href="https://weightle.ss" target="_blank" rel="noopener noreferrer">{t("More information about GLP direction steering on weightle.ss")}</a>
    </p>
  </div>
</details>
