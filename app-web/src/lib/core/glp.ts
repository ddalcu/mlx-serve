import { t } from "../i18n/i18n";
import { record } from "./client";
import type { Client } from "./client";

/** A steering vector of the model's list (`/props.glp.vectors`, `GET /v1/glp`). */
export type GlpVector = {
  /** Null when the file could not be read at load: the entry carries `problem` instead. */
  id: string | null;
  path: string;
  name: string;
  layers: number;
  firstLayer: number;
  lastLayer: number;
  width: number;
  /** The strength this vector applies at when a conversation picks it without naming one. */
  alpha: number;
  default: boolean;
  problem: string | null;
};

/** The model's default vector (`/props` `glp.default`, `GET /v1/glp`): what steers a conversation that sends no
 * `glp` field, now for a resident model, at its next load for any other. */
export type GlpDefault = {
  id: string;
  name: string;
  layers: number;
  firstLayer: number;
  lastLayer: number;
  alpha: number;
  hook: string;
};

/** The model's GLP state: its default and its whole list. */
export type GlpProps = { default: GlpDefault | null; vectors: GlpVector[] };

/** `GET`/`POST /v1/glp` for one model. */
export type GlpState = GlpProps & {
  model: string;
  key: string;
  takesVectors: boolean;
  /** Resident: a request is answered without a load. */
  loaded: boolean;
  /** A load is under way; the next request waits for it. */
  loading: boolean;
  /** A resident model reloading for a default that changed: the list is saved, the default is not in effect yet. */
  reload: "none" | "reloading";
};

/** One entry of a `POST /v1/glp` list: the file, and the strength to apply at (the file's own when omitted). */
export type GlpEntry = { path: string; alpha?: number };

/** Per-chat steering: no field, `false`, a loaded vector, or the model default at another alpha. */
export type GlpChoice = "auto" | "off" | { id: string; alpha: number } | { alpha: number };

export type GlpEffective = {
  steered: boolean;
  auto: boolean;
  name: string;
  alpha: number;
  /** The chat names a vector the model no longer lists: every send is refused until the chat picks another. */
  missing?: boolean;
  /** The model's list has not answered yet: steering is unconfirmed, never shown as on. */
  checking?: boolean;
  /** The chat's vector, or any listed entry, is broken: the chip says so in amber. */
  problem: boolean;
};

const text = (value: unknown) => (typeof value === "string" ? value : undefined);
const number = (value: unknown) =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

export function parseGlpVector(value: unknown): GlpVector | null {
  const row = record(value);
  const name = text(row.name);
  const path = text(row.path);
  if (!name || !path) return null;
  return {
    id: text(row.id) ?? null,
    path,
    name,
    layers: number(row.layers) ?? 0,
    firstLayer: number(row.first_layer) ?? 0,
    lastLayer: number(row.last_layer) ?? 0,
    width: number(row.width) ?? 0,
    alpha: number(row.alpha) ?? 1,
    default: row.default === true,
    problem: text(row.problem) ?? null,
  };
}

export function parseGlpVectors(value: unknown): GlpVector[] {
  return Array.isArray(value)
    ? value.map(parseGlpVector).filter((row): row is GlpVector => !!row)
    : [];
}

function parseGlpDefault(value: unknown): GlpDefault | null {
  const row = record(value);
  const name = text(row.name);
  if (!name) return null;
  return {
    id: text(row.id) ?? "",
    name,
    layers: number(row.layers) ?? 0,
    firstLayer: number(row.first_layer) ?? 0,
    lastLayer: number(row.last_layer) ?? 0,
    alpha: number(row.alpha) ?? 1,
    hook: text(row.hook) ?? "",
  };
}

/** `/props.glp`: the loaded model's default and list; null when the model takes no vectors. */
export function parsePropsGlp(value: unknown): GlpProps | null {
  const row = record(value);
  if (!("default" in row) && !("vectors" in row)) return null;
  return { default: parseGlpDefault(row.default), vectors: parseGlpVectors(row.vectors) };
}

/** `GET`/`POST /v1/glp`: the same shape plus the model, whether it is resident, and a reload under way. */
export function parseGlpState(value: unknown): GlpState | null {
  const row = record(value);
  const model = text(row.model);
  if (!model) return null;
  return {
    model,
    key: text(row.key) ?? "",
    takesVectors: row.takes_vectors === true,
    loaded: row.loaded === true,
    loading: row.loading === true,
    default: parseGlpDefault(row.default),
    vectors: parseGlpVectors(row.vectors),
    reload: row.reload === "reloading" ? "reloading" : "none",
  };
}

/** The model's GLP state, resident or not. */
export async function fetchGlp(client: Client, model: string): Promise<GlpState> {
  const state = parseGlpState(await client.json("/v1/glp", { query: { model } }));
  if (!state) throw new Error(t("The server returned an unreadable GLP list."));
  return state;
}

/** A path as it is pasted into the add field: Finder and some browsers quote it, a browser may prefix `file://`. */
export function glpPath(text: string): string {
  return text.trim().replace(/^file:\/\//, "").replace(/^"(.*)"$/, "$1").trim();
}

/** A stored choice from an older or corrupt session is `auto`, never a request the server would refuse. */
export function normalizeGlp(value: unknown): GlpChoice {
  if (value === "off") return "off";
  if (value === "auto" || value == null) return "auto";
  const row = record(value);
  const alpha = number(row.alpha);
  if (alpha === undefined) return "auto";
  const id = text(row.id);
  return id ? { id, alpha } : { alpha };
}

/** The chat request's `glp` field: absent for auto, `false` for off, else the vector and strength. */
export function glpField(choice: GlpChoice | undefined): {
  glp?: false | { id?: string; alpha: number };
} {
  if (!choice || choice === "auto") return {};
  if (choice === "off") return { glp: false };
  return {
    glp: "id" in choice ? { id: choice.id, alpha: choice.alpha } : { alpha: choice.alpha },
  };
}

export function glpEffective(
  choice: GlpChoice | undefined,
  vectors: GlpVector[],
  modelDefault: GlpDefault | null,
  listed = true,
): GlpEffective {
  const problem = vectors.some((v) => !!v.problem);
  if (choice === "off") return { steered: false, auto: false, name: "", alpha: 0, problem };
  if (!choice || choice === "auto")
    return modelDefault
      ? { steered: true, auto: true, name: modelDefault.name, alpha: modelDefault.alpha, problem }
      : { steered: false, auto: false, name: "", alpha: 0, problem };
  if ("id" in choice) {
    const vector = vectors.find((v) => v.id === choice.id);
    if (vector)
      return { steered: true, auto: false, name: vector.name, alpha: choice.alpha, problem: problem || !!vector.problem };
    // An id is an opaque key, never a user-facing vector name. An unavailable vector is not steering.
    return listed
      ? { steered: false, auto: false, name: "", alpha: 0, missing: true, problem: true }
      : { steered: false, auto: false, name: "", alpha: 0, checking: true, problem };
  }
  return {
    steered: true,
    auto: false,
    name: modelDefault?.name ?? t("the model default"),
    alpha: choice.alpha,
    problem,
  };
}

export function glpLabel(effective: GlpEffective): string {
  if (effective.checking) return t("GLP …");
  if (effective.missing) return t("GLP unavailable");
  return effective.steered ? t("GLP · α %@", [effective.alpha.toFixed(1)]) : t("GLP off");
}

/** Replace the model's whole list; the first entry becomes its default. */
export async function saveGlp(client: Client, model: string, vectors: GlpEntry[]): Promise<GlpState> {
  const state = parseGlpState(await client.json("/v1/glp", {}, { model, vectors }));
  if (!state) throw new Error(t("The server returned an unreadable GLP list."));
  return state;
}
