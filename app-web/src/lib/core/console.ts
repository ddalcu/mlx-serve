import apiReference from "./routes.json";
import type { Model } from "./models";
function apiPrefix(pathname: string) {
  let p = String(pathname || "");
  if (!p.startsWith("/")) return "";
  while (p.length > 1 && p.endsWith("/")) p = p.slice(0, -1);
  const slash = p.lastIndexOf("/");
  if (p.indexOf(".", slash) >= 0) p = p.slice(0, slash);
  return p === "/" ? "" : p;
}
const pageServer = (location: Pick<Location, 'origin' | 'pathname'>) =>
  location.origin + apiPrefix(location.pathname);
const shellQuote = (value: string) => "'" + value.replaceAll("'", "'\\''") + "'";
function curlExample(base: string, models: Model[]) {
  const model =
    models.find((m) => m.capabilities.includes("chat"))?.id ??
    "YOUR_CHAT_MODEL";
  return `curl ${shellQuote(base + "/v1/chat/completions")} \\\n  -H 'Content-Type: application/json' \\\n  -d ${shellQuote(JSON.stringify({ model, messages: [{ role: "user", content: "Hello!" }], stream: true }))}`;
}

/** The Code Launcher's agents, as `GET /launch?agent=` names them. */
const launchAgents = [
  ["claude", "Claude Code"],
  ["pi", "pi"],
  ["omp", "omp"],
  ["opencode", "OpenCode"],
  ["grok", "Grok"],
] as const;
/** Run on the agent's machine: the server writes the agent's config for itself and starts it.
 *  `base` rides along so the agent targets the URL this page reached, path prefix and https included. */
function launchCommand(base: string, agent: string, model?: string) {
  const query = `agent=${encodeURIComponent(agent)}` + (model ? `&model=${encodeURIComponent(model)}` : "") + `&base=${encodeURIComponent(base)}`;
  return `curl -fsSL ${shellQuote(`${base}/launch?${query}`)} | sh`;
}

export { apiPrefix, pageServer, curlExample, launchAgents, launchCommand, apiReference };
