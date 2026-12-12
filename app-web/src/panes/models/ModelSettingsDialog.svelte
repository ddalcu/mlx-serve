<script lang="ts">
  import { onMount } from "svelte";
  import Dialog from "../../components/Dialog.svelte";
  import { Client, record } from "../../lib/core/client";
  import type { Model } from "../../lib/core/models";
  import { t } from "../../lib/i18n/i18n";

  type Vector = { path: string; alpha: number | null; enabled: boolean };
  type VectorMeta = {
    ok: boolean;
    error?: string;
    name?: string;
    mode?: string;
    specVersion?: number;
    rank?: number;
    orthonormal?: boolean;
    alphaDefault?: number;
    hookPoint?: string;
    width?: number;
    layers?: number[];
    baseModel?: string;
    baseRevision?: string;
    hashDeclared?: boolean;
    hashVerified?: boolean;
  };

  let { model, client, onclose }: { model: Model; client: Client; onclose: () => void } = $props();
  let vectors = $state<Vector[]>([]);
  let metadata = $state<Record<string, VectorMeta>>({});
  let armed = $state<{ name: string; alpha: number } | null>(null);
  let newPath = $state("");
  let loading = $state(true);
  let saving = $state(false);
  let status = $state("");
  let failed = $state(false);

  const settingsPath = $derived(`/v1/models/${encodeURIComponent(model.id)}/glp-settings`);
  const fileName = (path: string) => path.split("/").pop() || path;
  const effectiveAlpha = (vector: Vector) => vector.alpha ?? metadata[vector.path]?.alphaDefault ?? 1;
  const firstEnabled = $derived(vectors.find((vector) => vector.enabled));

  function showError(error: unknown) {
    status = error instanceof Error ? error.message : String(error);
    failed = true;
  }

  async function loadMetadata(path: string) {
    if (metadata[path]) return;
    metadata[path] = { ok: false };
    try {
      const body = record(await client.json(`/v1/models/glp-vector-meta?model=${encodeURIComponent(model.id)}&path=${encodeURIComponent(path)}`));
      metadata[path] = {
        ok: body.ok === true,
        error: typeof body.error === "string" ? body.error : undefined,
        name: typeof body.name === "string" ? body.name : undefined,
        mode: typeof body.mode === "string" ? body.mode : undefined,
        specVersion: typeof body.specVersion === "number" ? body.specVersion : undefined,
        rank: typeof body.rank === "number" ? body.rank : undefined,
        orthonormal: body.orthonormal === true,
        alphaDefault: typeof body.alphaDefault === "number" ? body.alphaDefault : undefined,
        hookPoint: typeof body.hookPoint === "string" ? body.hookPoint : undefined,
        width: typeof body.width === "number" ? body.width : undefined,
        layers: Array.isArray(body.layers) ? body.layers.filter((layer): layer is number => typeof layer === "number") : [],
        baseModel: typeof body.baseModel === "string" ? body.baseModel : undefined,
        baseRevision: typeof body.baseRevision === "string" ? body.baseRevision : undefined,
        hashDeclared: body.hashDeclared === true,
        hashVerified: body.hashVerified === true,
      };
    } catch (error) {
      metadata[path] = { ok: false, error: error instanceof Error ? error.message : String(error) };
    }
  }

  async function load() {
    loading = true;
    failed = false;
    status = "";
    try {
      const body = record(await client.json(settingsPath));
      vectors = Array.isArray(body.vectors)
        ? body.vectors.flatMap((item) => {
            const vector = record(item);
            return typeof vector.path === "string"
              ? [{ path: vector.path, alpha: typeof vector.alpha === "number" ? vector.alpha : null, enabled: vector.enabled !== false }]
              : [];
          })
        : [];
      armed = body.armed === true && typeof body.vector_name === "string"
        ? { name: body.vector_name, alpha: typeof body.alpha_active === "number" ? body.alpha_active : 1 }
        : null;
      await Promise.all(vectors.filter((vector) => vector.enabled).map((vector) => loadMetadata(vector.path)));
    } catch (error) {
      showError(error);
    } finally {
      loading = false;
    }
  }

  function addVector() {
    const path = newPath.trim();
    if (!path) return;
    vectors.push({ path, alpha: null, enabled: true });
    newPath = "";
    void loadMetadata(path);
  }

  function makeDefault(index: number) {
    const [vector] = vectors.splice(index, 1);
    if (vector) vectors.unshift(vector);
  }

  async function save() {
    if (saving) return;
    saving = true;
    failed = false;
    status = t("Saving…");
    try {
      const bytes = await client.bytes(settingsPath, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ vectors, reload: true }),
      }, { timeoutMs: 300_000 });
      const body = record(JSON.parse(new TextDecoder().decode(bytes)));
      status = body.reloaded === true
        ? t("Saved and reloaded with the new GLP settings.")
        : t("Saved. Reload the model to apply the new GLP settings.");
      await load();
      if (!failed) status = body.reloaded === true
        ? t("Saved and reloaded with the new GLP settings.")
        : t("Saved. Reload the model to apply the new GLP settings.");
    } catch (error) {
      showError(error);
    } finally {
      saving = false;
    }
  }

  onMount(load);
</script>

<Dialog title={t("Model Settings")} {onclose} class="model-settings-dialog">
  {#snippet children()}
    <p class="model-settings-name">{model.id}</p>
    <section class="glp-settings" aria-labelledby="glp-settings-title">
      <div class="glp-heading">
        <div>
          <h3 id="glp-settings-title">{t("GLP steering")}</h3>
          <p>{t("Runtime control vectors. Alpha controls the dose; file identity is read-only.")}</p>
        </div>
        {#if armed}<span class="armed-badge">{t("Armed")} · {armed.name} · α={armed.alpha.toFixed(2)}</span>{/if}
      </div>

      {#if loading}
        <p>{t("Loading model settings…")}</p>
      {:else}
        {#if !vectors.length}<p class="empty-vectors">{t("No GLP vectors for this model.")}</p>{/if}
        {#each vectors as vector, index}
          <div class="vector-row" class:disabled={!vector.enabled}>
            <div class="vector-head">
              <input class="vector-toggle" type="checkbox" bind:checked={vector.enabled} aria-label={t("Enable %@", [fileName(vector.path)])} title={t("Off keeps the entry but loads the model stock")} />
              <span class="vector-name" title={vector.path}>{fileName(vector.path)}</span>
              {#if vector === firstEnabled}
                <span class="default-badge">{t("Default")}</span>
              {:else}
                <button class="link-button" type="button" onclick={() => makeDefault(index)}>{t("Make default")}</button>
              {/if}
              <button class="remove-vector" type="button" aria-label={t("Remove %@", [fileName(vector.path)])} onclick={() => vectors.splice(index, 1)}>×</button>
            </div>
            <div class="alpha-row">
              <label for="alpha-{index}">{t("Alpha")}</label>
              <input id="alpha-{index}" type="range" min="0" max="8" step="0.25" value={effectiveAlpha(vector)} disabled={!vector.enabled} oninput={(event) => { vector.alpha = Number(event.currentTarget.value); }} />
              <output for="alpha-{index}">{effectiveAlpha(vector).toFixed(2)}</output>
              <div class="alpha-stepper">
                <button type="button" aria-label={t("Decrease alpha")} disabled={!vector.enabled} onclick={() => { vector.alpha = Math.max(0, effectiveAlpha(vector) - 0.25); }}>−</button>
                <button type="button" aria-label={t("Increase alpha")} disabled={!vector.enabled} onclick={() => { vector.alpha = Math.min(8, effectiveAlpha(vector) + 0.25); }}>+</button>
              </div>
              <span class="alpha-source">{vector.alpha === null ? t("file") : t("custom")}</span>
            </div>
          </div>
        {/each}

        <div class="add-vector">
          <input type="text" bind:value={newPath} placeholder="/absolute/path/to/vector.gguf" aria-label={t("GLP vector path")} spellcheck="false" />
          <button type="button" disabled={!newPath.trim()} onclick={addVector}>{t("Add")}</button>
        </div>

        {#if firstEnabled}
          {@const meta = metadata[firstEnabled.path]}
          <details class="vector-identity">
            <summary>{t("File identity (read-only)")}</summary>
            {#if meta?.ok}
              <dl>
                <dt>{t("Mode")}</dt><dd>{meta.mode} · spec v{meta.specVersion} · rank {meta.rank}{meta.orthonormal ? ` · ${t("orthonormal")}` : ""}</dd>
                <dt>{t("Hook point")}</dt><dd>{meta.hookPoint}</dd>
                <dt>{t("Directions")}</dt><dd>{meta.layers?.length} layers · {meta.width}-d</dd>
                <dt>{t("Base model")}</dt><dd>{meta.baseModel}{meta.baseRevision ? ` @ ${meta.baseRevision}` : ""}</dd>
              </dl>
              {#if meta.hashDeclared}
                <p class:hash-mismatch={!meta.hashVerified}>{meta.hashVerified ? t("Content SHA-256 verified") : t("Content SHA-256 mismatch")}</p>
              {:else}
                <p>{t("Content SHA-256 not declared")}</p>
              {/if}
            {:else}
              <p>{meta?.error || t("Loading file identity…")}</p>
            {/if}
          </details>
        {/if}

        <div class="settings-actions">
          <button type="button" class="primary-action" disabled={saving} onclick={save}>{saving ? t("Saving…") : t("Save & reload")}</button>
        </div>
      {/if}
      <p class="settings-status" class:settings-error={failed} role="status">{status}</p>
      <p class="glp-learn-more">{t("More information about GLP steering directions on")} <a href="https://weightle.ss" target="_blank" rel="noreferrer">weightle.ss</a>.</p>
    </section>
  {/snippet}
</Dialog>

<style>
  .model-settings-name { overflow-wrap: anywhere; margin-top: 0; }
  .glp-heading { margin-bottom: 12px; }
  .glp-heading h3 { margin: 0; font-size: 0.9375rem; }
  .glp-heading p { margin: 4px 0 0; }
  .armed-badge { display: block; margin-top: 8px; overflow-wrap: anywhere; }
  .armed-badge, .default-badge { color: var(--status-ok); font-size: 0.6875rem; text-transform: uppercase; letter-spacing: 0.04em; }
  .vector-row { border: 1px solid var(--separator); border-radius: 8px; padding: 12px; margin: 8px 0; }
  .vector-row.disabled .vector-name { opacity: 0.5; }
  .vector-head { display: flex; align-items: center; gap: 9px; }
  .vector-toggle { appearance: none; position: relative; flex: 0 0 30px; width: 30px; height: 17px; margin: 0; border: 0; border-radius: 10px; background: var(--separator); cursor: pointer; }
  .vector-toggle:checked { background: var(--accent); }
  .vector-toggle::after { content: ""; position: absolute; top: 2px; left: 2px; width: 13px; height: 13px; border-radius: 50%; background: var(--surface-window); transition: left 0.15s; }
  .vector-toggle:checked::after { left: 15px; }
  .vector-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .link-button, .remove-vector { border: 0; background: transparent; padding: 2px 4px; color: var(--accent); font-size: 0.75rem; }
  .remove-vector { color: var(--text-tertiary); font-size: 1rem; }
  .alpha-row { display: flex; align-items: center; gap: 10px; margin-top: 10px; }
  .alpha-row label { margin: 0; color: var(--text-secondary); font-size: 0.75rem; }
  .alpha-row input[type="range"] { flex: 1; min-width: 60px; accent-color: var(--accent); }
  .alpha-row output { width: 38px; text-align: right; font: 0.8125rem ui-monospace, monospace; }
  .alpha-stepper { display: inline-flex; border: 1px solid var(--separator); border-radius: 6px; overflow: hidden; }
  .alpha-stepper button { width: 26px; height: 26px; border: 0; border-radius: 0; padding: 0; background: var(--surface-control); }
  .alpha-source { width: 42px; color: var(--text-tertiary); font-size: 0.6875rem; }
  .add-vector { display: flex; gap: 8px; margin-top: 14px; }
  .add-vector input { flex: 1; min-width: 0; font: 0.75rem ui-monospace, monospace; }
  .vector-identity { margin-top: 16px; border-top: 1px solid var(--separator); padding-top: 12px; }
  .vector-identity summary { cursor: pointer; color: var(--text-secondary); font-size: 0.75rem; }
  .vector-identity dl { display: grid; grid-template-columns: 90px 1fr; gap: 5px 12px; font-size: 0.75rem; }
  .vector-identity dt { color: var(--text-tertiary); }
  .vector-identity dd { margin: 0; overflow-wrap: anywhere; }
  .hash-mismatch { color: var(--status-error) !important; }
  .settings-actions { display: flex; justify-content: flex-end; margin-top: 16px; }
  .primary-action { background: var(--accent); color: white; }
  .settings-status { min-height: 18px; margin-bottom: 0; }
  .settings-error { color: var(--status-error) !important; }
  @media (max-width: 560px) {
    .alpha-source { display: none; }
    .link-button { display: none; }
  }
</style>
