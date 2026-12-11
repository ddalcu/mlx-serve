import { t } from "../i18n/i18n";
import { record } from "./client";
import type { Client } from "./client";

/** A steering vector the server holds loaded (`GET /v1/glp`). */
export type GlpVector = {
  id: string;
  name: string;
  layers: number;
  firstLayer: number;
  lastLayer: number;
  width: number;
  alphaDefault: number;
  baseModel: string;
  hook: string;
  launch: boolean;
};

/** The launch vector of the loaded model (`/props.glp`). */
export type GlpDefault = {
  name: string;
  layers: number;
  firstLayer: number;
  lastLayer: number;
  alpha: number;
  hook: string;
};

/** Per-chat steering: no field, `false`, a loaded vector, or the launch vector at another alpha. */
export type GlpChoice = "auto" | "off" | { id: string; alpha: number } | { alpha: number };

export type GlpEffective = {
  steered: boolean;
  auto: boolean;
  name: string;
  alpha: number;
  /** The chat names a vector this server no longer lists: every send is refused until the chat picks another. */
  missing?: boolean;
};

const text = (value: unknown) => (typeof value === "string" ? value : undefined);
const number = (value: unknown) =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

export function parseGlpVector(value: unknown): GlpVector | null {
  const row = record(value);
  const id = text(row.id);
  const name = text(row.name);
  if (!id || !name) return null;
  return {
    id,
    name,
    layers: number(row.layers) ?? 0,
    firstLayer: number(row.first_layer) ?? 0,
    lastLayer: number(row.last_layer) ?? 0,
    width: number(row.width) ?? 0,
    alphaDefault: number(row.alpha_default) ?? 1,
    baseModel: text(row.base_model) ?? "",
    hook: text(row.hook) ?? "",
    launch: row.launch === true,
  };
}

export function parseGlpVectors(value: unknown): GlpVector[] {
  const data = record(value).data;
  return Array.isArray(data)
    ? data.map(parseGlpVector).filter((row): row is GlpVector => !!row)
    : [];
}

export function parsePropsGlp(value: unknown): GlpDefault | null {
  const row = record(value);
  const name = text(row.name);
  if (!name) return null;
  return {
    name,
    layers: number(row.layers) ?? 0,
    firstLayer: number(row.first_layer) ?? 0,
    lastLayer: number(row.last_layer) ?? 0,
    alpha: number(row.alpha) ?? 1,
    hook: text(row.hook) ?? "",
  };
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
  serverDefault: GlpDefault | null,
  listed = true,
): GlpEffective {
  if (choice === "off") return { steered: false, auto: false, name: "", alpha: 0 };
  if (!choice || choice === "auto")
    return serverDefault
      ? { steered: true, auto: true, name: serverDefault.name, alpha: serverDefault.alpha }
      : { steered: false, auto: false, name: "", alpha: 0 };
  if ("id" in choice) {
    const vector = vectors.find((v) => v.id === choice.id);
    if (vector) return { steered: true, auto: false, name: vector.name, alpha: choice.alpha };
    // Until the list is read the name is not known yet; read, an id nothing lists is a vector this server unloaded.
    return listed
      ? { steered: true, auto: false, name: t("an unloaded vector"), alpha: choice.alpha, missing: true }
      : { steered: true, auto: false, name: choice.id, alpha: choice.alpha };
  }
  return {
    steered: true,
    auto: false,
    name: serverDefault?.name ?? t("Server default"),
    alpha: choice.alpha,
  };
}

export function glpLabel(effective: GlpEffective): string {
  return effective.steered
    ? t("GLP · %@ · α %@", [effective.name, effective.alpha.toFixed(1)])
    : t("GLP off");
}

export async function listGlp(client: Client): Promise<GlpVector[]> {
  return parseGlpVectors(await client.json("/v1/glp"));
}

export async function addGlp(client: Client, path: string): Promise<GlpVector> {
  const row = parseGlpVector(await client.json("/v1/glp", {}, { path }));
  if (!row) throw new Error(t("The server returned an unreadable GLP vector."));
  return row;
}
