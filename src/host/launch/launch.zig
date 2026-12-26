//! `mlx-serve launch <agent>` — configure and launch a third-party coding
//! agent against the local server, ollama-style (issue #188).
//!
//! The Swift app's `CLILauncher` + `AgentConfigs` are the DMG twin of this
//! file: same dedicated config dirs (`~/.mlx-serve/<agent>/`, NEVER a user's
//! real agent config), same env vars, same file shapes. Documented
//! duplication — change a contract on one side, change it on both
//! (`CLISetupInstructionsTests` pins the Swift side, the tests here and
//! `tests/test_launch_cmd.sh` pin this one).
//!
//! Flow: probe the server; if it's down, start the MLX Core app (`open -g -a`)
//! and wait — no app installed means instructions, not a mystery. Then read
//! `/v1/models`, derive each model's budget from its ADVERTISED context
//! (`budget.zig`, the same numbers the rows' `agent_budget` serves — never a
//! hardcoded window), write the agent's config, and exec it through a login
//! shell (`loginShell`) so the user's PATH (nvm, Homebrew, ~/.local/bin) resolves.

const std = @import("std");
const env = @import("../../env.zig");
const log = @import("../../sdk/util/log.zig");
const agent_skills = @import("agent_skills");

const budget_mod = @import("budget.zig");
pub const Budget = budget_mod.Budget;
pub const FALLBACK_BUDGET = budget_mod.FALLBACK_BUDGET;
pub const budgetForContext = budget_mod.budgetForContext;
pub const compactionReserve = budget_mod.compactionReserve;

/// One chat-capable /v1/models row as declared to an agent CLI.
pub const Entry = struct {
    id: []const u8,
    budget: Budget,
    vision: bool,
    loaded: bool,
};

pub const AgentKind = enum {
    claude,
    pi,
    omp,
    opencode,
    codex,
    hermes,
    aider,
    fx,
    grok,
    zcode,

    pub fn fromName(name: []const u8) ?AgentKind {
        if (std.mem.eql(u8, name, "chatgpt") or std.mem.eql(u8, name, "codex-cli")) return .codex;
        inline for (@typeInfo(AgentKind).@"enum".field_names, 0..) |f, i| {
            if (std.mem.eql(u8, name, f)) return @fromBackingInt(@intCast(i));
        }
        return null;
    }

    pub const names = "claude, pi, omp, opencode, codex (aliases: chatgpt, codex-cli), hermes, aider, fx, grok, zcode";
};

// ── Config builders (pure — unit-tested below) ──────────────────────────

/// The env var a keyed launch exports the server's key in, for agents that read it by name (codex, omp).
pub const key_env = "MLX_SERVE_API_KEY";

/// What an agent sends: the server's key, else a placeholder loopback ignores.
fn agentKey(key: []const u8) []const u8 {
    return if (key.len > 0) key else "mlx-serve";
}

/// The key as a launch script spells it: a reference to the environment `cmdLaunch` sets, since the script
/// rides the login shell's argv, which every local user can read.
fn scriptKey(keyed: bool) []const u8 {
    return if (keyed) "\"$" ++ key_env ++ "\"" else "mlx-serve";
}

/// pi reads a key as a template: a leading `!` runs a command and `$NAME` reads the env; `$$` and `$!` escape them.
pub fn piLiteral(allocator: std.mem.Allocator, key: []const u8) ![]u8 {
    const s = try std.mem.replaceOwned(u8, allocator, key, "$", "$$");
    if (!std.mem.startsWith(u8, s, "!")) return s;
    defer allocator.free(s);
    return std.mem.concat(allocator, u8, &.{ "$", s });
}

/// pi `models.json` — same shape the app's `AgentConfigs.piModelsJSON`
/// writes, with every chat-capable model in the array so in-session
/// `/model` can switch (the app adds a live-list extension on top; the CLI
/// bakes the launch-time snapshot).
pub fn piModelsJson(allocator: std.mem.Allocator, base_url: []const u8, key: []const u8, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const pi_key = try piLiteral(allocator, agentKey(key));
    defer allocator.free(pi_key);
    try out.print(allocator,
        \\{{
        \\  "providers": {{
        \\    "mlx": {{
        \\      "baseUrl": "{s}/v1",
        \\      "api": "openai-completions",
        \\      "apiKey": {f},
        \\      "compat": {{
        \\        "supportsDeveloperRole": false,
        \\        "supportsReasoningEffort": true,
        \\        "maxTokensField": "max_tokens"
        \\      }},
        \\      "models": [
    , .{ base_url, std.json.fmt(pi_key, .{}) });
    for (entries, 0..) |e, i| {
        try out.print(allocator,
            \\{s}
            \\        {{"id": "{s}", "name": "{s} (mlx-serve)", "input": [{s}],
            \\         "contextWindow": {d}, "maxTokens": {d}, "reasoning": true,
            \\         "thinkingLevelMap": {{"off": "none", "xhigh": "xhigh", "max": "max"}}}}
        , .{
            if (i == 0) "" else ",",
            e.id,
            e.id,
            if (e.vision) "\"text\", \"image\"" else "\"text\"",
            e.budget.context,
            e.budget.output,
        });
    }
    try out.appendSlice(allocator,
        \\
        \\      ]
        \\    }
        \\  }
        \\}
    );
    return out.toOwnedSlice(allocator);
}

/// oh-my-pi `models.yml` — static chat-capable list, deliberately not omp's
/// openai-models-list discovery (it would put every media model in the
/// coding picker at omp's 128k default). Same rationale as the app builder.
pub fn ompModelsYml(allocator: std.mem.Allocator, base_url: []const u8, key: []const u8, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\# written by mlx-serve — custom `mlx` provider for oh-my-pi (omp).
        \\# Regenerated at each launch; edits here are overwritten.
        \\providers:
        \\  mlx:
        \\    baseUrl: {s}/v1
        \\    api: openai-completions
        \\    apiKey: {s}
        \\    compat:
        \\      supportsDeveloperRole: false
        \\      supportsReasoningEffort: true
        \\      maxTokensField: max_tokens
        \\      thinkingFormat: openai
        \\      reasoningDisableMode: none-effort
        \\    models:
        \\
    , .{ base_url, if (key.len > 0) key_env else "mlx-serve" });
    for (entries) |e| {
        try out.print(allocator,
            \\      - id: "{s}"
            \\        name: "{s} (mlx-serve)"
            \\        reasoning: true
            \\        thinking:
            \\          mode: effort
            \\          efforts: [minimal, low, medium, high, xhigh]
            \\        input: [{s}]
            \\        cost:
            \\          input: 0
            \\          output: 0
            \\          cacheRead: 0
            \\          cacheWrite: 0
            \\        contextWindow: {d}
            \\        maxTokens: {d}
            \\
        , .{ e.id, e.id, if (e.vision) "text, image" else "text", e.budget.context, e.budget.output });
    }
    return out.toOwnedSlice(allocator);
}

/// opencode sends `reasoning_effort` only when the model declares it; without
/// it every turn ran thinking-off. Variants are its in-session effort picker.
const opencode_reasoning =
    \\"options": {"reasoningEffort": "medium"}, "variants": {"none": {"reasoningEffort": "none"}, "low": {"reasoningEffort": "low"}, "medium": {"reasoningEffort": "medium"}, "high": {"reasoningEffort": "high"}}
;

/// opencode config — carried inline via OPENCODE_CONFIG_CONTENT (merges over
/// the user's own config, no file writes); the script shell-quotes it (`appendQuoted`).
/// The top-level `"model"` is the only way to select one: opencode has no
/// root `--model` flag. `limit.output` is the room opencode keeps free before
/// compacting (it never sends max_tokens), so it carries the reserve, not the
/// response cap; `compaction` scales its global buffer/keep to the model's
/// window: the defaults compact a 24k window before its first reply.
pub fn opencodeJson(allocator: std.mem.Allocator, base_url: []const u8, keyed: bool, entries: []const Entry, model: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"$schema\": \"https://opencode.ai/config.json\", ");
    const pinned = try std.fmt.allocPrint(allocator, "mlx/{s}", .{model});
    defer allocator.free(pinned);
    try out.print(allocator, "\"model\": {f}, ", .{std.json.fmt(pinned, .{})});
    var ctx: u64 = FALLBACK_BUDGET.context;
    for (entries) |e| {
        if (std.mem.eql(u8, e.id, model)) {
            ctx = e.budget.context;
            break;
        }
    }
    const reserve = compactionReserve(ctx);
    try out.print(allocator, "\"compaction\": {{\"buffer\": {d}, \"keep\": {{\"tokens\": {d}}}}}, ", .{ reserve, @min(15000, reserve) });
    try out.appendSlice(allocator, "\"skills\": {\"paths\": [\"~/.mlx-serve/" ++ skill_dir ++ "\"]}, ");
    try out.print(allocator,
        \\"provider": {{"mlx": {{"npm": "@ai-sdk/openai-compatible", "name": "MLX Serve (local)", "options": {{"baseURL": "{s}/v1"
    , .{base_url});
    // The config rides the launch script, so it names the key (opencode substitutes `{env:…}`), never holds it.
    if (keyed) try out.appendSlice(allocator, ", \"apiKey\": \"{env:" ++ key_env ++ "}\"");
    try out.appendSlice(allocator, "}, \"models\": {");
    for (entries, 0..) |e, i| {
        const name = try std.fmt.allocPrint(allocator, "{s} (mlx-serve)", .{e.id});
        defer allocator.free(name);
        try out.print(allocator, "{s}{f}: {{\"name\": {f},{s} \"limit\": {{\"context\": {d}, \"output\": {d}}}, {s}}}", .{
            if (i == 0) "" else ", ",
            std.json.fmt(e.id, .{}),
            std.json.fmt(name, .{}),
            if (e.vision) " \"attachment\": true," else "",
            e.budget.context,
            compactionReserve(e.budget.context),
            opencode_reasoning,
        });
    }
    try out.appendSlice(allocator, "}}}}");
    return out.toOwnedSlice(allocator);
}

/// pi `settings.json`: compaction numbers scaled to the window, everything
/// else (theme, packages, the user's own `enabled`) kept. pi compacts when
/// context exceeds window - reserveTokens and keeps keepRecentTokens; its
/// defaults (16384 / 20000) never compact a 24k window while max_tokens
/// shrinks to 1.
pub fn mergePiSettingsJson(allocator: std.mem.Allocator, existing: []const u8, ctx: u64) ![]u8 {
    const trimmed = std.mem.trim(u8, existing, " \t\r\n");
    const body = if (trimmed.len == 0) "{}" else existing;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch
        try std.json.parseFromSlice(std.json.Value, allocator, "{}", .{});
    if (parsed.value != .object) {
        parsed.deinit();
        parsed = try std.json.parseFromSlice(std.json.Value, allocator, "{}", .{});
    }
    defer parsed.deinit();
    const a = parsed.arena.allocator();

    var compaction: std.json.ObjectMap = .empty;
    if (parsed.value.object.get("compaction")) |c| {
        if (c == .object) compaction = c.object;
    }
    const reserve = compactionReserve(ctx);
    try compaction.put(a, "reserveTokens", .{ .integer = @intCast(@min(16384, reserve + 4096)) });
    try compaction.put(a, "keepRecentTokens", .{ .integer = @intCast(reserve) });

    var obj = parsed.value.object;
    try obj.put(a, "compaction", .{ .object = compaction });
    parsed.value = .{ .object = obj };
    return try std.json.Stringify.valueAlloc(allocator, parsed.value, .{});
}

/// fx keeps custom providers only in `~/.fx/settings.json` (no config-dir
/// override), so the launcher owns ONE key there, `providers.mlx-serve`, and
/// selects it per launch with FX_PROVIDER/FX_MODEL: the user's default
/// provider and every other setting stay as found. fx rejects unknown keys.
pub const fx_provider = "mlx-serve";

/// The user's fx `settings.json` with our provider set. A file that is not a
/// JSON object is an error, never replaced.
pub fn mergeFxSettingsJson(allocator: std.mem.Allocator, existing: []const u8, base_url: []const u8, entries: []const Entry) ![]u8 {
    const trimmed = std.mem.trim(u8, existing, " \t\r\n");
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, if (trimmed.len == 0) "{}" else existing, .{}) catch
        return error.UnreadableFxSettings;
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnreadableFxSettings;
    const a = parsed.arena.allocator();

    var metadata: std.json.ObjectMap = .empty;
    for (entries) |e| {
        var m: std.json.ObjectMap = .empty;
        try m.put(a, "context_window", .{ .integer = @intCast(e.budget.context) });
        try m.put(a, "max_output_tokens", .{ .integer = @intCast(e.budget.output) });
        try m.put(a, "supports_tool_use", .{ .bool = true });
        try m.put(a, "supports_vision", .{ .bool = e.vision });
        try metadata.put(a, e.id, .{ .object = m });
    }
    var auth: std.json.ObjectMap = .empty;
    try auth.put(a, "type", .{ .string = "none" });
    var provider: std.json.ObjectMap = .empty;
    try provider.put(a, "protocol", .{ .string = "openai-chat-completions" });
    try provider.put(a, "base_url", .{ .string = try std.fmt.allocPrint(a, "{s}/v1", .{base_url}) });
    try provider.put(a, "auth", .{ .object = auth });
    try provider.put(a, "model_metadata", .{ .object = metadata });

    var providers: std.json.ObjectMap = .empty;
    if (parsed.value.object.get("providers")) |p| {
        if (p == .object) providers = p.object;
    }
    try providers.put(a, fx_provider, .{ .object = provider });
    try parsed.value.object.put(a, "providers", .{ .object = providers });
    return std.json.Stringify.valueAlloc(allocator, parsed.value, .{ .whitespace = .indent_2 });
}

/// One `-c key="value"` arg: codex parses the value as a TOML string, then
/// the whole arg is shell-quoted.
fn appendCodexOverride(out: *std.ArrayList(u8), allocator: std.mem.Allocator, key: []const u8, value: []const u8) !void {
    var arg = std.ArrayList(u8).empty;
    defer arg.deinit(allocator);
    try arg.appendSlice(allocator, key);
    try arg.appendSlice(allocator, "=\"");
    for (value) |c| {
        if (c == '"' or c == '\\') try arg.append(allocator, '\\');
        try arg.append(allocator, c);
    }
    try arg.append(allocator, '"');
    if (out.items.len != 0) try out.append(allocator, ' ');
    try out.appendSlice(allocator, "-c ");
    try appendQuoted(out, allocator, arg.items);
}

/// codex launch-line overrides, merged over the user's own config.toml so
/// nothing is written into their Codex home. Responses wire API only; keyless
/// unless `keyed` (then `env_key` names `key_env`). A zero advertised context leaves codex's own default.
pub fn codexConfigOverrides(allocator: std.mem.Allocator, base_url: []const u8, keyed: bool, model: []const u8, budget: Budget) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const url = try std.fmt.allocPrint(allocator, "{s}/v1", .{base_url});
    defer allocator.free(url);
    try appendCodexOverride(&out, allocator, "model", model);
    try appendCodexOverride(&out, allocator, "model_provider", "mlx");
    if (budget.context > 0) try out.print(allocator, " -c model_context_window={d}", .{budget.context});
    try appendCodexOverride(&out, allocator, "model_providers.mlx.name", "MLX Serve (local)");
    try appendCodexOverride(&out, allocator, "model_providers.mlx.base_url", url);
    try appendCodexOverride(&out, allocator, "model_providers.mlx.wire_api", "responses");
    if (keyed) try appendCodexOverride(&out, allocator, "model_providers.mlx.env_key", key_env);
    return out.toOwnedSlice(allocator);
}

/// codex's built-in fallback names tools the current binary no longer
/// declares, so local models get this in-repo file instead. Retire both
/// when codex ships instructions for registry-less models.
const codex_model_instructions = @embedFile("../../assets/codex_model_instructions.md");
const codex_instructions_path = ".mlx-serve/codex/model-instructions.md";

/// grok `config.toml` under a dedicated GROK_HOME. A dummy XAI_API_KEY fails
/// grok's key probe against xAI, so the credential is each model's `api_key`.
/// Helper calls (titles, image descriptions, suggestions) default to xAI model
/// ids, which would reach our server and load its default model: they are
/// pinned to the launched one.
pub fn grokConfigToml(allocator: std.mem.Allocator, base_url: []const u8, key: []const u8, model: []const u8, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\# written by mlx-serve — dedicated GROK_HOME, regenerated at each launch.
        \\[models]
        \\default = "{s}"
        \\session_summary = "{s}"
        \\image_description = "{s}"
        \\prompt_suggestion = "{s}"
        \\
    , .{ model, model, model, model });
    for (entries) |e| {
        try out.print(allocator,
            \\
            \\[model."{s}"]
            \\model = "{s}"
            \\base_url = "{s}/v1"
            \\name = "{s} (mlx-serve)"
            \\api_key = {f}
            \\context_window = {d}
            \\max_completion_tokens = {d}
            \\supports_reasoning_effort = true
            \\reasoning_efforts = ["none", "low", "medium", "high"]
            \\inference_idle_timeout_secs = 1800
            \\
        , .{ e.id, e.id, base_url, e.id, std.json.fmt(agentKey(key), .{}), e.budget.context, e.budget.output });
    }
    return out.toOwnedSlice(allocator);
}

/// hermes `config.yaml` — mirrors what `hermes setup`'s custom-endpoint flow
/// saves (see the app's AgentConfigs.hermesConfigYAML; verified against
/// hermes_cli source).
pub fn hermesConfigYaml(allocator: std.mem.Allocator, base_url: []const u8, key: []const u8, model: []const u8, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\# written by mlx-serve — regenerated at each launch. Mirrors what
        \\# `hermes setup`'s custom-endpoint flow saves, so the first run starts
        \\# configured instead of launching the wizard.
        \\model:
        \\  default: "{s}"
        \\  provider: custom
        \\  base_url: "{s}/v1"
        \\  api_key: {f}
        \\  api_mode: chat_completions
        \\custom_providers:
        \\  - name: mlx-serve
        \\    base_url: "{s}/v1"
        \\    api_key: {f}
        \\    model: "{s}"
        \\    api_mode: chat_completions
        \\    models:
        \\
    , .{ model, base_url, std.json.fmt(agentKey(key), .{}), base_url, std.json.fmt(agentKey(key), .{}), model });
    for (entries) |e| {
        try out.print(allocator, "      \"{s}\":\n        context_length: {d}\n", .{ e.id, e.budget.context });
    }
    return out.toOwnedSlice(allocator);
}

/// hermes `.env` — the first-run wizard kill switch: OPENAI_BASE_URL alone
/// marks a provider as configured. Lives under HERMES_HOME like config.yaml.
pub fn hermesEnvFile(allocator: std.mem.Allocator, base_url: []const u8, key: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\# written by mlx-serve — OPENAI_BASE_URL marks a provider as configured,
        \\# which is what keeps the first-run setup wizard out of the session.
        \\OPENAI_BASE_URL={s}/v1
        \\OPENAI_API_KEY=
    , .{base_url});
    // python-dotenv expands `${VAR}` unless the value is single-quoted, and a single-quoted value cannot hold `'`.
    const k = agentKey(key);
    if (!needsShellQuoting(k)) {
        try out.appendSlice(allocator, k);
    } else if (std.mem.indexOfScalar(u8, k, '\'') == null) {
        try out.print(allocator, "'{s}'", .{k});
    } else {
        try out.print(allocator, "{f}", .{std.json.fmt(k, .{})});
    }
    try out.append(allocator, '\n');
    return out.toOwnedSlice(allocator);
}

/// aider model metadata (litellm's registry format) — the real context
/// window for every openai/<id> model.
pub fn aiderMetadataJson(allocator: std.mem.Allocator, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\n");
    for (entries, 0..) |e, i| {
        try out.print(allocator,
            \\{s}  "openai/{s}": {{
            \\    "max_input_tokens": {d},
            \\    "max_output_tokens": {d},
            \\    "max_tokens": {d},
            \\    "input_cost_per_token": 0,
            \\    "output_cost_per_token": 0,
            \\    "litellm_provider": "openai",
            \\    "mode": "chat"
            \\  }}
        , .{ if (i == 0) "" else ",\n", e.id, e.budget.context, e.budget.output, e.budget.output });
    }
    try out.appendSlice(allocator, "\n}\n");
    return out.toOwnedSlice(allocator);
}

/// ZCode personal provider config (`ZCODE_PERSONAL_PROVIDER_CONFIG_FILE`,
/// schema 1): one rule per chat model so ZCode never guesses limits from the id.
pub fn zcodeConfigJson(allocator: std.mem.Allocator, base_url: []const u8, key: []const u8, model: []const u8, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\{{"schemaVersion":1,"config":{{
        \\"providerOrder":["mlx"],
        \\"defaultModelSelection":{{"providerId":"mlx","modelId":{f},"options":{{"reasoningLevel":"medium"}}}},
        \\"providerConfigRules":{{"providerRules":[{{"providerId":"mlx","providerName":"mlx-serve","enabled":true,"config":{{
        \\"group":"standard-personal","access":{{"type":"api-key","apiKey":{f}}},
        \\"api":{{"type":"openai-chat-completions","baseUrl":"{s}/v1"}},"personalModelIds":[
    , .{ std.json.fmt(model, .{}), std.json.fmt(agentKey(key), .{}), base_url });
    for (entries, 0..) |e, i| {
        try out.print(allocator, "{s}{f}", .{ if (i == 0) "" else ",", std.json.fmt(e.id, .{}) });
    }
    try out.appendSlice(allocator, "]}}]},\"modelConfigRules\":{\"manualProviderModelRules\":[],\"providerModelRules\":[");
    for (entries, 0..) |e, i| {
        try out.print(allocator,
            \\{s}{{"providerId":"mlx","modelId":{f},"config":{{"enabled":true,
            \\"properties":{{"contextWindow":{d},"requiresMfjsToolSchema":false,
            \\"inputFormat":{{"supportsText":true,"supportsImage":{},"supportsVideo":false,"supportsAudio":false,"supportsPdf":false}},
            \\"outputFormat":{{"supportsText":true}},"supportsToolCall":true,"supportsJsonSchemaOutput":false,
            \\"supportsNativeWebSearch":false,"supportsMidConversationSystem":false}},
            \\"optionSpecs":{{"reasoningLevel":{{"values":["none","low","medium","high"],"map":"{{\"reasoning_effort\": reasoningLevel}}"}},
            \\"maxOutputTokens":{{"max":{d},"map":"{{\"max_tokens\": maxOutputTokens}}"}}}}}}}}
        , .{ if (i == 0) "" else ",", std.json.fmt(e.id, .{}), e.budget.context, e.vision, e.budget.output });
    }
    try out.appendSlice(allocator, "]}}}\n");
    return out.toOwnedSlice(allocator);
}

/// The login shell the agent runs under (a login shell = the user's real PATH): the
/// user's own `$SHELL` binary when it speaks POSIX sh, as the script body does. Otherwise
/// (fish, nushell) /bin/zsh on macOS, whose ~/.zprofile is where Homebrew's PATH lives,
/// and bash, else sh, on Linux, which may have no zsh at all.
pub fn loginShellFor(shell_env: ?[]const u8, macos: bool, has_bash: bool) []const u8 {
    if (shell_env) |sh| {
        const base = std.fs.path.basename(sh);
        if (std.mem.eql(u8, base, "zsh") or std.mem.eql(u8, base, "bash")) return sh;
    }
    if (macos) return "/bin/zsh";
    return if (has_bash) "bash" else "sh";
}

fn loginShell() []const u8 {
    const has_bash = std.c.access("/bin/bash", std.c.X_OK) == 0 or std.c.access("/usr/bin/bash", std.c.X_OK) == 0;
    return loginShellFor(env.span(.SHELL), @import("builtin").os.tag == .macos, has_bash);
}

// ── Launch script assembly ──────────────────────────────────────────────

/// Shell-quote one extra passthrough arg (single quotes, '\'' escape).
fn appendQuoted(out: *std.ArrayList(u8), allocator: std.mem.Allocator, arg: []const u8) !void {
    try out.append(allocator, '\'');
    for (arg) |c| {
        if (c == '\'') try out.appendSlice(allocator, "'\\''") else try out.append(allocator, c);
    }
    try out.append(allocator, '\'');
}

fn appendExtras(out: *std.ArrayList(u8), allocator: std.mem.Allocator, extras: []const []const u8) !void {
    for (extras) |a| {
        try out.append(allocator, ' ');
        try appendQuoted(out, allocator, a);
    }
}

fn needsShellQuoting(arg: []const u8) bool {
    for (arg) |c| {
        if (!(std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, ".-_/+:@=", c) != null)) return true;
    }
    return arg.len == 0;
}

/// An agent argument derived from a model id: quoted only when it carries
/// shell-significant bytes, so ordinary ids keep the exact script bytes.
fn appendModelArg(out: *std.ArrayList(u8), allocator: std.mem.Allocator, arg: []const u8) !void {
    try out.append(allocator, ' ');
    return appendModelValue(out, allocator, arg);
}

fn appendModelValue(out: *std.ArrayList(u8), allocator: std.mem.Allocator, arg: []const u8) !void {
    if (needsShellQuoting(arg)) return appendQuoted(out, allocator, arg);
    return out.appendSlice(allocator, arg);
}

pub fn contextFloor(kind: AgentKind) u64 {
    return budget_mod.contextFloor(@tagName(kind));
}

/// The script body run through `<loginShell()> -l -c` (login shell = the user's
/// real PATH). Configs are written by `writeConfigs` BEFORE this runs; the
/// script only exports env and execs the agent — same split as the app's
/// prepareConfig / scriptBody.
pub fn scriptFor(allocator: std.mem.Allocator, kind: AgentKind, base_url: []const u8, keyed: bool, model: []const u8, budget: Budget, opencode_config: ?[]const u8, extras: []const []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    if (budget.context > 0 and budget.context < contextFloor(kind)) {
        try out.print(allocator, "echo 'mlx-serve: the model advertises a {d}-token context; {s} needs {d}+ to work well (raise --ctx-size or Settings > Server > Context size).' >&2\n", .{ budget.context, @tagName(kind), contextFloor(kind) });
    }
    try out.print(allocator, "export MLX_SERVE_URL='{s}'\n", .{base_url});
    switch (kind) {
        .claude => {
            try out.print(allocator,
                \\export ANTHROPIC_BASE_URL='{s}'
                \\export ANTHROPIC_API_KEY=
                \\export ANTHROPIC_AUTH_TOKEN=
            , .{base_url});
            try out.appendSlice(allocator, scriptKey(keyed));
            try out.appendSlice(allocator, "\nexport CLAUDE_CODE_ATTRIBUTION_HEADER=0\n");
            for ([_][]const u8{ "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL" }) |name| {
                try out.print(allocator, "export {s}=", .{name});
                try appendModelValue(&out, allocator, model);
                try out.append(allocator, '\n');
            }
            try out.print(allocator,
                \\export CLAUDE_CODE_MAX_OUTPUT_TOKENS={d}
                \\export CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1
                \\export API_TIMEOUT_MS=3600000
                \\export CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS=1800000
                \\export CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000
                \\export CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS=1800000
                \\
            , .{budget.output});
            // A long prefill and a long think on a local model outlast Claude Code's stream watchdogs; a fallback
            // re-sends the whole prompt as a non-stream request, which then times out and retries.
            // Claude Code assumes 200k for a model outside its catalog; declare the advertised context verbatim.
            if (budget.context > 0) {
                try out.print(allocator, "export CLAUDE_CODE_MAX_CONTEXT_TOKENS={d}\n", .{budget.context});
            }
            try out.print(allocator, "claude --plugin-dir \"$HOME/.mlx-serve/{s}\" --model", .{claude_plugin_dir});
            try appendModelArg(&out, allocator, model);
        },
        .pi => {
            try out.appendSlice(allocator,
                \\export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/pi"
                \\pi --provider mlx --model
            );
            try appendModelArg(&out, allocator, model);
        },
        .omp => {
            // omp still reads pi's env spelling (measured on v17 — the OMP_
            // rename reached only its help text); export both.
            try out.appendSlice(allocator,
                \\export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/omp"
                \\export OMP_CODING_AGENT_DIR="$HOME/.mlx-serve/omp"
                \\omp --model
            );
            const omp_model = try std.fmt.allocPrint(allocator, "mlx/{s}", .{model});
            defer allocator.free(omp_model);
            try appendModelArg(&out, allocator, omp_model);
        },
        .opencode => {
            // Models resolve in a shared background service that never sees our env: the config pins
            // the model and `--standalone` keeps the session in this process.
            try out.appendSlice(allocator, "export OPENCODE_CONFIG_CONTENT=");
            try appendQuoted(&out, allocator, opencode_config.?);
            try out.appendSlice(allocator, "\nopencode --standalone");
        },
        .codex => {
            // Match Swift resolution order: PATH, then the current and legacy bundle layouts.
            try out.appendSlice(allocator,
                \\CODEX_BIN="$(command -v codex)"
                \\if [ -z "$CODEX_BIN" ]; then
                \\  for app in "/Applications/ChatGPT.app" "/Applications/Codex.app" "$HOME/Applications/ChatGPT.app" "$HOME/Applications/Codex.app"; do
                \\    for rel in "Contents/Resources/codex-cli/bin/codex" "Contents/Resources/codex"; do
                \\      if [ -x "$app/$rel" ]; then CODEX_BIN="$app/$rel"; break 2; fi
                \\    done
                \\  done
                \\fi
                \\if [ -z "$CODEX_BIN" ]; then echo "codex is not installed: npm install -g @openai/codex, or install the ChatGPT app"; exit 127; fi
            );
            const overrides = try codexConfigOverrides(allocator, base_url, keyed, model, budget);
            defer allocator.free(overrides);
            // The gate is evaluated at exec time so `launch --print` stays switchable.
            // A function, not a word-split variable (zsh passes an unquoted expansion
            // as ONE argument); the file test skips an override whose file is missing.
            const off = "[ \"${MLX_SERVE_CODEX_MODEL_INSTRUCTIONS:-}\" = off ] || [ \"${MLX_SERVE_CODEX_MODEL_INSTRUCTIONS:-}\" = 0 ]";
            try out.print(allocator, "\nif {s}; then\ncodex_launch() {{ \"$CODEX_BIN\" {s} \"$@\"; }}\nelse\ncodex_launch() {{ if [ -f \"$HOME/{s}\" ]; then \"$CODEX_BIN\" {s} -c \"model_instructions_file=\\\"$HOME/{s}\\\"\" \"$@\"; else \"$CODEX_BIN\" {s} \"$@\"; fi; }}\nfi\ncodex_launch", .{ off, overrides, codex_instructions_path, overrides, codex_instructions_path, overrides });
        },
        .hermes => {
            try out.appendSlice(allocator,
                \\export HERMES_HOME="$HOME/.mlx-serve/hermes"
                \\hermes
            );
        },
        .zcode => {
            try out.appendSlice(allocator,
                \\export ZCODE_DATA_BASE_DIR="$HOME/.mlx-serve/zcode"
                \\export ZCODE_STORAGE_DIR="$HOME/.mlx-serve/zcode/storage"
                \\export ZCODE_PERSONAL_PROVIDER_CONFIG_FILE="$HOME/.mlx-serve/zcode/provider_config.json"
                \\if ! command -v zcode >/dev/null 2>&1; then echo "zcode is not installed: build or install ZCode (https://github.com/zai-org/ZCode)" >&2; exit 127; fi
                \\zcode
            );
        },
        .aider => {
            try out.print(allocator,
                \\export OPENAI_API_BASE='{s}/v1'
                \\export OPENAI_API_KEY=
            , .{base_url});
            try out.appendSlice(allocator, scriptKey(keyed));
            try out.appendSlice(allocator, "\naider --model");
            const aider_model = try std.fmt.allocPrint(allocator, "openai/{s}", .{model});
            defer allocator.free(aider_model);
            try appendModelArg(&out, allocator, aider_model);
            try out.appendSlice(allocator, " --weak-model");
            try appendModelArg(&out, allocator, aider_model);
            try out.appendSlice(allocator, " --model-metadata-file ~/.mlx-serve/aider/model-metadata.json");
        },
        .fx => {
            try out.print(allocator,
                \\export FX_PROVIDER={s}
                \\export FX_MODEL={s}
                \\fx
            , .{ fx_provider, model });
        },
        .grok => {
            try out.appendSlice(allocator,
                \\export GROK_HOME="$HOME/.mlx-serve/grok"
                \\grok
            );
        },
    }
    try appendExtras(&out, allocator, extras);
    try out.append(allocator, '\n');
    return out.toOwnedSlice(allocator);
}

// ── Server discovery / model pick ───────────────────────────────────────

fn homeDir() []const u8 {
    return std.mem.span(env.get(.HOME) orelse return "/tmp");
}

/// curl's argv: a keyed request reads its header from stdin (`-H @-`), since argv is in the
/// world-readable process table.
fn curlArgv(allocator: std.mem.Allocator, opts: []const []const u8, url: []const u8, keyed: bool) ![]const []const u8 {
    return std.mem.concat(allocator, []const u8, &.{ &.{"curl"}, opts, if (keyed) &.{ "-H", "@-" } else &.{}, &.{url} });
}

/// Runs curl against our server (never HF, so the only credential is its own key): its stdout and exit code.
fn curl(allocator: std.mem.Allocator, io: std.Io, opts: []const []const u8, url: []const u8, key: []const u8) !struct { code: u8, out: []u8 } {
    const argv = try curlArgv(allocator, opts, url, key.len > 0);
    defer allocator.free(argv);
    var child = std.process.spawn(io, .{ .argv = argv, .stdin = .pipe, .stdout = .pipe, .stderr = .ignore }) catch return error.FetchFailed;
    defer child.kill(io);
    {
        var in_buf: [512]u8 = undefined;
        var w = child.stdin.?.writer(io, &in_buf);
        if (key.len > 0) w.interface.print("Authorization: Bearer {s}\n", .{key}) catch return error.FetchFailed;
        w.interface.flush() catch return error.FetchFailed;
        child.stdin.?.close(io);
        child.stdin = null;
    }
    var out_buf: [16 * 1024]u8 = undefined;
    var r = child.stdout.?.reader(io, &out_buf);
    const out = r.interface.allocRemaining(allocator, .limited(16 * 1024 * 1024)) catch return error.FetchFailed;
    errdefer allocator.free(out);
    const term = child.wait(io) catch return error.FetchFailed;
    return .{ .code = switch (term) {
        .exited => |c| c,
        else => 255,
    }, .out = out };
}

fn curlGet(allocator: std.mem.Allocator, io: std.Io, url: []const u8, key: []const u8) ![]u8 {
    const res = try curl(allocator, io, &.{ "-fsS", "-m", "5" }, url, key);
    if (res.code != 0) {
        allocator.free(res.out);
        return error.FetchFailed;
    }
    return res.out;
}

fn serverUp(allocator: std.mem.Allocator, io: std.Io, base_url: []const u8) bool {
    const url = std.fmt.allocPrint(allocator, "{s}/health", .{base_url}) catch return false;
    defer allocator.free(url);
    const body = curlGet(allocator, io, url, "") catch return false;
    allocator.free(body);
    return true;
}

/// `open -g -b <bundle id>` finds the app under any bundle name; nonzero exit =
/// the app isn't installed, which is the detection.
fn tryStartApp(allocator: std.mem.Allocator, io: std.Io) bool {
    const result = std.process.run(allocator, io, .{
        .argv = &.{ "open", "-g", "-b", "com.dalcu.mlx-core" },
    }) catch return false;
    defer allocator.free(result.stdout);
    defer allocator.free(result.stderr);
    return switch (result.term) {
        .exited => |code| code == 0,
        else => false,
    };
}

pub const Models = struct {
    arena: std.heap.ArenaAllocator,
    entries: []Entry,

    pub fn deinit(self: *Models) void {
        self.arena.deinit();
    }
};

fn fetchChatEntries(allocator: std.mem.Allocator, io: std.Io, base_url: []const u8, key: []const u8) !Models {
    const url = try std.fmt.allocPrint(allocator, "{s}/v1/models", .{base_url});
    defer allocator.free(url);
    const body = try curlGet(allocator, io, url, key);
    defer allocator.free(body);
    return parseChatEntries(allocator, body);
}

/// The model a launch serves: `want` when it is a chat row (null when it is
/// not), else the first loaded row, else the first (/v1/models lists the
/// default first).
pub fn pickEntry(entries: []const Entry, want: ?[]const u8) ?Entry {
    if (want) |w| {
        for (entries) |e| if (std.mem.eql(u8, e.id, w)) return e;
        return null;
    }
    for (entries) |e| if (e.loaded) return e;
    return if (entries.len > 0) entries[0] else null;
}

/// Parse /v1/models into the chat-capable entries (media/embedding models
/// never enter a coding agent's picker — same rule as the app's
/// AgentModelEntry.chatEntries). Context comes from meta.context_length,
/// falling back to the top-level twin.
pub fn parseChatEntries(allocator: std.mem.Allocator, body: []const u8) !Models {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch return error.BadModelsJson;
    const data = switch (parsed) {
        .object => |o| o.get("data") orelse return error.BadModelsJson,
        else => return error.BadModelsJson,
    };
    if (data != .array) return error.BadModelsJson;

    var list = std.ArrayList(Entry).empty;
    for (data.array.items) |row| {
        if (row != .object) continue;
        const obj = row.object;
        const id_val = obj.get("id") orelse continue;
        if (id_val != .string or id_val.string.len == 0) continue;

        // Chat-capable only; a row with no capabilities key is an old build
        // that serves chat.
        var chat = true;
        var vision = false;
        if (obj.get("capabilities")) |caps| {
            if (caps == .array) {
                chat = caps.array.items.len == 0;
                for (caps.array.items) |c| {
                    if (c != .string) continue;
                    if (std.mem.eql(u8, c.string, "chat")) chat = true;
                    if (std.mem.eql(u8, c.string, "vision")) vision = true;
                    if (std.mem.eql(u8, c.string, "embeddings")) chat = false;
                }
            }
        }
        if (!chat) continue;

        var ctx: u64 = 0;
        if (obj.get("meta")) |meta| {
            if (meta == .object) {
                if (meta.object.get("context_length")) |v| {
                    if (v == .integer and v.integer > 0) ctx = @intCast(v.integer);
                }
            }
        }
        if (ctx == 0) {
            if (obj.get("context_length")) |v| {
                if (v == .integer and v.integer > 0) ctx = @intCast(v.integer);
            }
        }
        var loaded = false;
        if (obj.get("loaded")) |v| loaded = v == .bool and v.bool;

        try list.append(a, .{
            .id = try a.dupe(u8, id_val.string),
            // A row with no number yet (its context is decided when it loads) declares none: nothing is baked for it.
            .budget = if (ctx > 0) budgetForContext(ctx) else .{ .context = 0, .output = 0 },
            .vision = vision,
            .loaded = loaded,
        });
    }
    return .{ .arena = arena, .entries = try list.toOwnedSlice(a) };
}

/// The rows an agent's config lists: those whose context the server has decided.
pub fn bakeable(a: std.mem.Allocator, entries: []const Entry) ![]Entry {
    var out = std.ArrayList(Entry).empty;
    for (entries) |e| if (e.budget.context > 0) try out.append(a, e);
    return out.toOwnedSlice(a);
}

/// Why a launch on `chosen` stops before writing anything; null when it may go on.
pub fn noNumberRefusal(buf: []u8, chosen: Entry) ?[]const u8 {
    if (chosen.budget.context > 0) return null;
    return std.fmt.bufPrint(buf, "the context of {s} is decided when it loads, and it is not loaded: load it first (the app, or POST /v1/load-model), then launch again. Nothing was written.", .{chosen.id}) catch "the model's context is decided when it loads: load it first, then launch again";
}

// ── Config writes ───────────────────────────────────────────────────────

/// The shared skill folder under `~/.mlx-serve`, and the Claude Code plugin
/// that carries it (Claude has no skills dir we own; `--plugin-dir` loads it).
const skill_dir = "skills/" ++ agent_skills.name;
const claude_plugin_dir = "claude/plugin";
const claude_plugin_json_path = claude_plugin_dir ++ "/.claude-plugin/plugin.json";
const claude_plugin_json = "{\"name\": \"mlx-serve\", \"description\": \"Skills for the local mlx-serve server\"}\n";

/// Where each agent discovers skills inside its dedicated config dir; opencode
/// reads `skills.paths` from its inline config instead. Codex gets none: no
/// `-c` key for a skills root, and a home link would reach every codex session.
fn agentSkillLink(kind: AgentKind) ?[]const u8 {
    return switch (kind) {
        .pi => "pi/skills/" ++ agent_skills.name,
        .omp => "omp/skills/" ++ agent_skills.name,
        .hermes => "hermes/skills/" ++ agent_skills.name,
        .grok => "grok/skills/" ++ agent_skills.name,
        .claude => claude_plugin_dir ++ "/skills/" ++ agent_skills.name,
        .codex, .opencode, .aider, .fx, .zcode => null,
    };
}

/// Install the mlx-serve skill under `root` (`~/.mlx-serve`) wherever it is
/// missing, and link it into the agent's skills dir. Never overwrites: the
/// user's edits stick, the app's "Update System Prompt and Skills" refreshes.
pub fn installSkill(allocator: std.mem.Allocator, io: std.Io, root: []const u8, kind: AgentKind) !void {
    var dir = try std.Io.Dir.cwd().createDirPathOpen(io, root, .{});
    defer dir.close(io);
    try dir.createDirPath(io, skill_dir);
    for (agent_skills.files) |f| {
        const sub = try std.fmt.allocPrint(allocator, skill_dir ++ "/{s}", .{f.name});
        defer allocator.free(sub);
        dir.writeFile(io, .{ .sub_path = sub, .data = f.bytes, .flags = .{ .exclusive = true } }) catch |err| switch (err) {
            error.PathAlreadyExists => {},
            else => return err,
        };
    }
    const link = agentSkillLink(kind) orelse return;
    if (kind == .claude) {
        try dir.createDirPath(io, claude_plugin_dir ++ "/.claude-plugin");
        dir.writeFile(io, .{
            .sub_path = claude_plugin_json_path,
            .data = claude_plugin_json,
            .flags = .{ .exclusive = true },
        }) catch |err| switch (err) {
            error.PathAlreadyExists => {},
            else => return err,
        };
    }
    try dir.createDirPath(io, std.fs.path.dirname(link).?);
    const target = try std.fmt.allocPrint(allocator, "{s}/" ++ skill_dir, .{root});
    defer allocator.free(target);
    dir.symLink(io, target, link, .{ .is_directory = true }) catch |err| switch (err) {
        error.PathAlreadyExists => {},
        else => return err,
    };
}

/// One file an agent reads, at `path` under $HOME.
/// `merged`: the data merges onto the file's own contents, which a served script
/// cannot read, so it writes the file only where there is none.
pub const ConfigFile = struct { path: []const u8, data: []const u8, private: bool = false, merged: bool = false };

/// What a merge keeps: the file's bytes, `{}` when it is missing or when
/// there is no `io` (a script served to another machine keeps nothing).
fn existingOrEmpty(a: std.mem.Allocator, io: ?std.Io, rel_or_abs: []const u8) ![]const u8 {
    const i = io orelse return "{}";
    const path = if (std.fs.path.isAbsolute(rel_or_abs)) rel_or_abs else try std.fmt.allocPrint(a, "{s}/{s}", .{ homeDir(), rel_or_abs });
    return std.Io.Dir.cwd().readFileAlloc(i, path, a, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => "{}",
        else => err,
    };
}

/// The agent's config files (the app's prepareConfig twin), allocated in `a`
/// (an arena). opencode carries its config inline; codex settings ride the
/// launch line and only the instructions file is written.
fn configFiles(a: std.mem.Allocator, io: ?std.Io, kind: AgentKind, base_url: []const u8, key: []const u8, model: []const u8, budget: Budget, entries: []const Entry) ![]ConfigFile {
    var files = std.ArrayList(ConfigFile).empty;
    // A file holding the server's key is owner-only.
    const keyed = key.len > 0;
    switch (kind) {
        .claude, .opencode => {},
        .codex => try files.append(a, .{ .path = codex_instructions_path, .data = codex_model_instructions }),
        .pi => {
            try files.append(a, .{ .path = ".mlx-serve/pi/models.json", .data = try piModelsJson(a, base_url, key, entries), .private = keyed });
            const existing = try existingOrEmpty(a, io, ".mlx-serve/pi/settings.json");
            try files.append(a, .{ .path = ".mlx-serve/pi/settings.json", .data = try mergePiSettingsJson(a, existing, budget.context), .merged = true });
        },
        .omp => try files.append(a, .{ .path = ".mlx-serve/omp/models.yml", .data = try ompModelsYml(a, base_url, key, entries) }),
        .hermes => {
            try files.append(a, .{ .path = ".mlx-serve/hermes/config.yaml", .data = try hermesConfigYaml(a, base_url, key, model, entries), .private = keyed });
            try files.append(a, .{ .path = ".mlx-serve/hermes/.env", .data = try hermesEnvFile(a, base_url, key), .private = keyed });
        },
        .zcode => try files.append(a, .{ .path = ".mlx-serve/zcode/provider_config.json", .data = try zcodeConfigJson(a, base_url, key, model, entries), .private = keyed }),
        .aider => try files.append(a, .{ .path = ".mlx-serve/aider/model-metadata.json", .data = try aiderMetadataJson(a, entries) }),
        .fx => {
            const existing = try existingOrEmpty(a, io, ".fx/settings.json");
            try files.append(a, .{ .path = ".fx/settings.json", .data = try mergeFxSettingsJson(a, existing, base_url, entries), .private = true, .merged = true });
        },
        .grok => try files.append(a, .{ .path = ".mlx-serve/grok/config.toml", .data = try grokConfigToml(a, base_url, key, model, entries), .private = keyed }),
    }
    return files.items;
}

fn writeConfigs(allocator: std.mem.Allocator, io: std.Io, kind: AgentKind, base_url: []const u8, key: []const u8, model: []const u8, budget: Budget, entries: []const Entry) !void {
    const root = try std.fmt.allocPrint(allocator, "{s}/.mlx-serve", .{homeDir()});
    defer allocator.free(root);
    try installSkill(allocator, io, root, kind);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var home = try std.Io.Dir.cwd().createDirPathOpen(io, homeDir(), .{});
    defer home.close(io);
    for (try configFiles(arena.allocator(), io, kind, base_url, key, model, budget, entries)) |f| {
        try home.createDirPath(io, std.fs.path.dirname(f.path).?);
        // The create mode applies to a new file only: one an older launch left 0644 is tightened before
        // the key goes into it.
        if (f.private and comptime @import("builtin").os.tag != .windows) {
            const abs = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ homeDir(), f.path }, 0);
            defer allocator.free(abs);
            _ = std.c.chmod(abs, 0o600);
        }
        try home.writeFile(io, .{ .sub_path = f.path, .data = f.data, .flags = if (f.private) privateFileFlags() else .{} });
    }
}

/// Owner-only on POSIX; Windows has no mode bits (files inherit the profile's ACL).
fn privateFileFlags() std.Io.Dir.CreateFileOptions {
    if (comptime @import("builtin").os.tag == .windows) return .{};
    return .{ .permissions = .fromMode(0o600) };
}

// ── Served launch script (`GET /launch`) ────────────────────────────────

/// Agents the web console offers.
pub fn webLaunchable(kind: AgentKind) bool {
    return switch (kind) {
        .claude, .pi, .omp, .opencode, .grok => true,
        else => false,
    };
}

const heredoc_end = "MLX_SERVE_EOF";

fn appendHeredoc(out: *std.ArrayList(u8), a: std.mem.Allocator, path: []const u8, data: []const u8, keep_existing: bool) !void {
    var lines = std.mem.splitScalar(u8, data, '\n');
    while (lines.next()) |line| if (std.mem.eql(u8, line, heredoc_end)) return error.HeredocCollision;
    try out.print(a, "mkdir -p \"$HOME/{s}\"\n", .{std.fs.path.dirname(path).?});
    if (keep_existing) try out.print(a, "[ -e \"$HOME/{s}\" ] || ", .{path});
    try out.print(a, "cat > \"$HOME/{s}\" <<'" ++ heredoc_end ++ "'\n{s}{s}" ++ heredoc_end ++ "\n", .{
        path, data, if (std.mem.endsWith(u8, data, "\n")) "" else "\n",
    });
}

/// A POSIX sh script that configures `kind` for `base_url` and starts it, for a
/// machine that may not have mlx-serve (`curl -fsSL <server>/launch?agent=… | sh`):
/// the files `launch` writes, then its launch script through a login shell on
/// the terminal (stdin is the pipe).
pub fn remoteScript(allocator: std.mem.Allocator, kind: AgentKind, base_url: []const u8, model: []const u8, budget: Budget, entries: []const Entry) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out = std.ArrayList(u8).empty;
    try out.print(a, "#!/bin/sh\n# mlx-serve: {s} via {s}\nset -e\n", .{ @tagName(kind), base_url });
    for (agent_skills.files) |f| {
        try appendHeredoc(&out, a, try std.fmt.allocPrint(a, ".mlx-serve/" ++ skill_dir ++ "/{s}", .{f.name}), f.bytes, true);
    }
    if (kind == .claude) try appendHeredoc(&out, a, ".mlx-serve/" ++ claude_plugin_json_path, claude_plugin_json, true);
    if (agentSkillLink(kind)) |link| {
        try out.print(a, "mkdir -p \"$HOME/.mlx-serve/{s}\"\n[ -e \"$HOME/.mlx-serve/{s}\" ] || [ -L \"$HOME/.mlx-serve/{s}\" ] || ln -s \"$HOME/.mlx-serve/" ++ skill_dir ++ "\" \"$HOME/.mlx-serve/{s}\"\n", .{ std.fs.path.dirname(link).?, link, link, link });
    }
    for (try configFiles(a, null, kind, base_url, "", model, budget, entries)) |f| try appendHeredoc(&out, a, f.path, f.data, f.merged);

    const oc: ?[]const u8 = if (kind == .opencode) try opencodeJson(a, base_url, false, entries, model) else null;
    const run = try scriptFor(a, kind, base_url, false, model, budget, oc, &.{});
    try out.appendSlice(a, "login=$(command -v zsh || command -v bash || echo sh)\ns=");
    try appendQuoted(&out, a, run);
    // The agent's stdin is the terminal the output goes to, /dev/tty only as a last resort: agents
    // built on Bun (Claude Code, oh-my-pi, OpenCode) and Grok cannot watch a reopened /dev/tty on macOS.
    // The redirect rides the exec, because sh is still reading this script from stdin.
    try out.appendSlice(a,
        \\
        \\if [ ! -t 0 ]; then if [ -t 2 ]; then exec "$login" -l -c "$s" 0<&2; elif [ -t 1 ]; then exec "$login" -l -c "$s" 0<&1; elif (: </dev/tty) 2>/dev/null; then exec "$login" -l -c "$s" </dev/tty; fi; fi
        \\exec "$login" -l -c "$s"
        \\
    );
    return allocator.dupe(u8, out.items);
}

// ── Command entry ───────────────────────────────────────────────────────

/// What `launch` hands its login shell: OpenCode's inline config, then the agent's script. It rides that
/// shell's argv, so it only ever names the key (`scriptKey`, `{env:…}`).
fn launchScript(allocator: std.mem.Allocator, kind: AgentKind, base_url: []const u8, key: []const u8, model: []const u8, budget: Budget, entries: []const Entry, extras: []const []const u8) ![]u8 {
    const oc_config: ?[]u8 = if (kind == .opencode) try opencodeJson(allocator, base_url, key.len > 0, entries, model) else null;
    defer if (oc_config) |c| allocator.free(c);
    return scriptFor(allocator, kind, base_url, key.len > 0, model, budget, oc_config, extras);
}

const LaunchArgs = struct {
    kind: AgentKind,
    model: ?[]const u8 = null,
    url: ?[]const u8 = null,
    api_key: ?[]const u8 = null,
    port: u16 = 11234,
    print_only: bool = false,
    no_start: bool = false,
    extras: []const []const u8 = &.{},
};

fn parseLaunchArgs(args: []const []const u8) !LaunchArgs {
    if (args.len == 0) return error.Usage;
    if (std.mem.eql(u8, args[0], "-h") or std.mem.eql(u8, args[0], "--help")) return error.Help;
    const kind = AgentKind.fromName(args[0]) orelse return error.UnknownAgent;
    var out = LaunchArgs{ .kind = kind };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--")) {
            out.extras = args[i + 1 ..];
            break;
        } else if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.Usage;
            out.model = args[i];
        } else if (std.mem.eql(u8, arg, "--url")) {
            i += 1;
            if (i >= args.len) return error.Usage;
            out.url = std.mem.trimEnd(u8, args[i], "/");
        } else if (std.mem.eql(u8, arg, "--api-key")) {
            i += 1;
            if (i >= args.len) return error.Usage;
            out.api_key = args[i];
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) return error.Usage;
            out.port = std.fmt.parseInt(u16, args[i], 10) catch return error.Usage;
        } else if (std.mem.eql(u8, arg, "--print")) {
            out.print_only = true;
        } else if (std.mem.eql(u8, arg, "--no-start")) {
            out.no_start = true;
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            return error.Help;
        } else {
            return error.Usage;
        }
    }
    return out;
}

const launch_usage = std.fmt.comptimePrint(
    \\usage: mlx-serve launch <agent> [options] [-- <extra agent args>]
    \\
    \\agents: {s}
    \\
    \\options:
    \\  --model <id>   Serve this model (default: the server's default model)
    \\  --url <base>   Server base URL (default: http://127.0.0.1:<port>)
    \\  --port <n>     Server port for the default URL (default: 11234)
    \\  --api-key <k>  The server's --api-key, for the agent and the model list
    \\                 (default: $MLX_SERVE_API_KEY, the safe form: argv is
    \\                 visible to every user in `ps`)
    \\  --print        Write the config files and print the launch script
    \\                 instead of running the agent
    \\  --no-start     Never auto-start the MLX-Serve app when the server is down
    \\
    \\Anything after `--` is passed to the agent, e.g.:
    \\  mlx-serve launch codex -- resume
    \\
, .{AgentKind.names});

pub fn cmdLaunch(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    const parsed = parseLaunchArgs(args) catch |err| {
        switch (err) {
            error.Help => return std.Io.File.stdout().writeStreamingAll(io, launch_usage),
            error.UnknownAgent => log.err("unknown agent '{s}' — supported: {s}\n", .{ args[0], AgentKind.names }),
            else => {},
        }
        log.err("{s}", .{launch_usage});
        std.process.exit(1);
    };

    var url_buf: [64]u8 = undefined;
    const base_url = parsed.url orelse std.fmt.bufPrint(&url_buf, "http://127.0.0.1:{d}", .{parsed.port}) catch unreachable;
    const key = std.mem.trim(u8, parsed.api_key orelse if (env.get(.MLX_SERVE_API_KEY)) |v| std.mem.span(v) else "", " \t\r\n");
    if (key.len > 0) {
        // The agent's shell inherits it: the script only names it (`scriptKey`).
        const z = try allocator.dupeSentinel(u8, key, 0);
        env.set(.MLX_SERVE_API_KEY, z);
    }
    if (key.len > 0 and parsed.kind == .fx) log.warn("fx has no API key setting: it reaches only a server that exempts this machine\n", .{});

    if (!serverUp(allocator, io, base_url)) {
        if (parsed.no_start or !tryStartApp(allocator, io)) {
            log.err("no mlx-serve server at {s}.\n", .{base_url});
            log.err("start one first:  mlx-serve serve   (or: mlx-serve run <model>)\n", .{});
            log.err("or install the MLX-Serve app: https://github.com/ddalcu/mlx-serve/releases\n", .{});
            std.process.exit(1);
        }
        log.info("starting the MLX-Serve app…\n", .{});
        var waited: usize = 0;
        while (!serverUp(allocator, io, base_url)) : (waited += 1) {
            if (waited >= 60) {
                log.err("the app started but its server never came up at {s} —\n", .{base_url});
                log.err("pick a model in the app (or check its port), then rerun.\n", .{});
                std.process.exit(1);
            }
            std.Io.sleep(io, .fromMilliseconds(1000), .real) catch {};
        }
    }

    // The server may still be scanning/loading right after boot — poll until
    // a chat-capable model shows up (a stub is fine: the first request
    // hot-loads it).
    var models: Models = undefined;
    var polls: usize = 0;
    while (true) : (polls += 1) {
        models = fetchChatEntries(allocator, io, base_url, key) catch |err| {
            log.err("could not read {s}/v1/models: {s}\n", .{ base_url, @errorName(err) });
            if (key.len == 0) log.err("a server started with --api-key needs it here too: --api-key <key> or MLX_SERVE_API_KEY\n", .{});
            std.process.exit(1);
        };
        if (models.entries.len > 0) break;
        models.deinit();
        if (polls >= 30) {
            log.err("no chat-capable model on {s} — pull one first (mlx-serve pull <model>)\n", .{base_url});
            std.process.exit(1);
        }
        std.Io.sleep(io, .fromMilliseconds(1000), .real) catch {};
    }
    defer models.deinit();

    const chosen = pickEntry(models.entries, parsed.model) orelse {
        log.err("model '{s}' is not on {s} — available:\n", .{ parsed.model.?, base_url });
        for (models.entries) |e| log.err("  {s}\n", .{e.id});
        std.process.exit(1);
    };
    var refusal_buf: [320]u8 = undefined;
    if (noNumberRefusal(&refusal_buf, chosen)) |why| {
        log.err("{s}\n", .{why});
        std.process.exit(1);
    }
    const baked = try bakeable(allocator, models.entries);
    defer allocator.free(baked);

    writeConfigs(allocator, io, parsed.kind, base_url, key, chosen.id, chosen.budget, baked) catch |err| {
        log.err("could not write the {s} config: {s}\n", .{ @tagName(parsed.kind), @errorName(err) });
        std.process.exit(1);
    };

    const script = try launchScript(allocator, parsed.kind, base_url, key, chosen.id, chosen.budget, baked, parsed.extras);
    defer allocator.free(script);

    if (parsed.print_only) {
        var stdout_buf: [8192]u8 = undefined;
        var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
        if (key.len > 0) stdout_w.interface.writeAll("# reads the server's key from $" ++ key_env ++ "\n") catch {};
        stdout_w.interface.writeAll(script) catch {};
        stdout_w.interface.flush() catch {};
        return;
    }

    log.info("launching {s} with {s} ({d}K context) via {s}\n", .{
        @tagName(parsed.kind), chosen.id, chosen.budget.context / 1024, base_url,
    });
    const shell = loginShell();
    var child = std.process.spawn(io, .{
        .argv = &.{ shell, "-l", "-c", script },
        .stdin = .inherit,
        .stdout = .inherit,
        .stderr = .inherit,
    }) catch {
        log.err("could not start {s}\n", .{shell});
        std.process.exit(1);
    };
    const term = child.wait(io) catch std.process.exit(1);
    switch (term) {
        .exited => |code| std.process.exit(code),
        else => std.process.exit(1),
    }
}

// ── Tests ───────────────────────────────────────────────────────────────

const t = std.testing;

test "a row with no context yet bakes nothing: never the 32768 fallback, and a launch on it stops by name" {
    const body =
        \\{"data":[{"id":"bank","loaded":false,"context_length":null,"max_model_len":null,"capabilities":["chat"],"meta":{"context_length":null,"context_state":"at_load"}},
        \\{"id":"m2","loaded":true,"context_length":131072,"capabilities":["chat"],"meta":{"context_length":131072}}]}
    ;
    var models = try parseChatEntries(t.allocator, body);
    defer models.deinit();
    try t.expectEqual(@as(u64, 0), models.entries[0].budget.context);
    var buf: [320]u8 = undefined;
    try t.expect(noNumberRefusal(&buf, models.entries[0]) != null);
    try t.expect(noNumberRefusal(&buf, models.entries[1]) == null);
    const baked = try bakeable(t.allocator, models.entries);
    defer t.allocator.free(baked);
    try t.expectEqual(@as(usize, 1), baked.len);
    const pi = try piModelsJson(t.allocator, "http://x:1", "", models.entries);
    defer t.allocator.free(pi);
    try t.expect(std.mem.indexOf(u8, pi, "32768") == null);
}

test "omp models.yml: static per-model entries, no discovery, thinking level as reasoning_effort" {
    const entries = [_]Entry{
        .{ .id = "m1", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true },
        .{ .id = "m2", .budget = .{ .context = 262144, .output = 65536 }, .vision = true, .loaded = false },
    };
    const yml = try ompModelsYml(t.allocator, "http://127.0.0.1:11234", "", &entries);
    defer t.allocator.free(yml);
    try t.expect(std.mem.indexOf(u8, yml, "discovery") == null);
    try t.expect(std.mem.indexOf(u8, yml, "baseUrl: http://127.0.0.1:11234/v1") != null);
    try t.expect(std.mem.indexOf(u8, yml, "contextWindow: 4096") != null);
    try t.expect(std.mem.indexOf(u8, yml, "contextWindow: 262144") != null);
    try t.expect(std.mem.indexOf(u8, yml, "input: [text, image]") != null);
    // thinkingFormat qwen sent only enable_thinking: every omp level ran the server default.
    try t.expect(std.mem.indexOf(u8, yml, "thinkingFormat: openai") != null);
    try t.expect(std.mem.indexOf(u8, yml, "reasoningDisableMode: none-effort") != null);
    try t.expect(std.mem.indexOf(u8, yml, "efforts: [minimal, low, medium, high, xhigh]") != null);
}

test "codex overrides: responses wire API, keyless, advertised context" {
    const ov = try codexConfigOverrides(t.allocator, "http://127.0.0.1:11234", false, "m1", .{ .context = 90112, .output = 45056 });
    defer t.allocator.free(ov);
    try t.expectEqualStrings(
        "-c 'model=\"m1\"' -c 'model_provider=\"mlx\"' -c model_context_window=90112" ++
            " -c 'model_providers.mlx.name=\"MLX Serve (local)\"'" ++
            " -c 'model_providers.mlx.base_url=\"http://127.0.0.1:11234/v1\"'" ++
            " -c 'model_providers.mlx.wire_api=\"responses\"'",
        ov,
    );
}

test "codex overrides: a zero advertised context omits model_context_window" {
    const ov = try codexConfigOverrides(t.allocator, "http://x:1", false, "m1", .{ .context = 0, .output = 0 });
    defer t.allocator.free(ov);
    try t.expect(std.mem.indexOf(u8, ov, "model_context_window") == null);
    try t.expect(std.mem.indexOf(u8, ov, "-c 'model_providers.mlx.base_url=\"http://x:1/v1\"'") != null);
}

test "codex overrides escape a model id for TOML, then for the shell" {
    const ov = try codexConfigOverrides(t.allocator, "http://x:1", false, "o'ne\"il\\m", .{ .context = 0, .output = 0 });
    defer t.allocator.free(ov);
    try t.expect(std.mem.startsWith(u8, ov, "-c 'model=\"o'\\''ne\\\"il\\\\m\"' -c 'model_provider=\"mlx\"'"));
}

test "codex launch ships the current-contract instructions file under its dedicated dir" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const files = try configFiles(arena.allocator(), null, .codex, "http://x:1", "", "m1", .{ .context = 0, .output = 0 }, &.{});
    var shipped: ?[]const u8 = null;
    for (files) |f| {
        if (std.mem.eql(u8, f.path, ".mlx-serve/codex/model-instructions.md")) shipped = f.data;
    }
    const data = shipped orelse return error.MissingInstructionsFile;
    try t.expectEqualStrings(codex_model_instructions, data);
    // A CLI without a dedicated patch tool must receive a single patch on stdin.
    const start = "```sh\n";
    var remaining = data;
    for ([_][]const u8{
        "*** Begin Patch\n*** Add File: note.txt\n+first line\n+second line\n*** End Patch\n",
        "*** Begin Patch\n*** Update File: note.txt\n@@\n-second line\n+edited line\n+another line\n*** End Patch\n",
    }) |expected| {
        const example = (std.mem.indexOf(u8, remaining, start) orelse return error.MissingPatchExample) + start.len;
        const end = std.mem.indexOfPos(u8, remaining, example, "\n```") orelse return error.UnclosedExample;
        const probe = try std.mem.concat(arena.allocator(), u8, &.{
            "apply_patch() { [ \"$#\" -eq 0 ] || exit 1; cat; }\n",
            remaining[example..end],
        });
        const result = try std.process.run(arena.allocator(), t.io, .{ .argv = &.{ "/bin/sh", "-c", probe } });
        try t.expect(result.term == .exited and result.term.exited == 0);
        try t.expectEqualStrings(expected, result.stdout);
        remaining = remaining[end..];
    }
    try t.expect(std.mem.indexOf(u8, data, "Preamble") == null);
    try t.expect(std.mem.indexOf(u8, data, "GPT") == null);
    try t.expect(std.mem.indexOf(u8, data, "exec_command") != null);
}

test "codex script gates the instructions override on MLX_SERVE_CODEX_MODEL_INSTRUCTIONS" {
    const script = try scriptFor(t.allocator, .codex, "http://x:1", false, "m1", .{ .context = 4096, .output = 1024 }, null, &.{});
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "if [ \"${MLX_SERVE_CODEX_MODEL_INSTRUCTIONS:-}\" = off ] || [ \"${MLX_SERVE_CODEX_MODEL_INSTRUCTIONS:-}\" = 0 ]; then") != null);
    try t.expect(std.mem.indexOf(u8, script, "codex_launch() { \"$CODEX_BIN\" -c 'model=\"m1\"' -c 'model_provider=\"mlx\"' -c model_context_window=4096 -c 'model_providers.mlx.name=\"MLX Serve (local)\"' -c 'model_providers.mlx.base_url=\"http://x:1/v1\"' -c 'model_providers.mlx.wire_api=\"responses\"' \"$@\"; }") != null);
    try t.expect(std.mem.indexOf(u8, script, "if [ -f \"$HOME/.mlx-serve/codex/model-instructions.md\" ]; then") != null);
    try t.expect(std.mem.indexOf(u8, script, "-c \"model_instructions_file=\\\"$HOME/.mlx-serve/codex/model-instructions.md\\\"\" \"$@\"; else \"$CODEX_BIN\"") != null);
    try t.expect(std.mem.endsWith(u8, script, "codex_launch\n"));
}

test "codex gets no skill link" {
    try t.expect(agentSkillLink(.codex) == null);
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    try installSkill(t.allocator, io, root, .codex);
    try t.expect(tmp.dir.access(io, "codex", .{}) == error.FileNotFound);
}

test "model args ride the invocation quoted only when they need it" {
    const odd = try scriptFor(t.allocator, .claude, "http://x:1", false, "a b'c", .{ .context = 65536, .output = 32768 }, null, &.{});
    defer t.allocator.free(odd);
    try t.expect(std.mem.indexOf(u8, odd, "--model 'a b'\\''c'") != null);
    const plain = try scriptFor(t.allocator, .omp, "http://x:1", false, "ok/m1", .{ .context = 65536, .output = 32768 }, null, &.{});
    defer t.allocator.free(plain);
    try t.expect(std.mem.indexOf(u8, plain, "omp --model mlx/ok/m1\n") != null);
}

test "pi models.json and opencode config parse as JSON and stay single-quote-free" {
    const entries = [_]Entry{
        .{ .id = "m1", .budget = .{ .context = 4096, .output = 1024 }, .vision = true, .loaded = true },
        .{ .id = "m2", .budget = .{ .context = 8192, .output = 2048 }, .vision = false, .loaded = false },
    };
    const pi_json = try piModelsJson(t.allocator, "http://127.0.0.1:11234", "", &entries);
    defer t.allocator.free(pi_json);
    const oc_json = try opencodeJson(t.allocator, "http://127.0.0.1:11234", false, &entries, "m1");
    defer t.allocator.free(oc_json);
    for ([_][]const u8{ pi_json, oc_json }) |json| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
        defer parsed.deinit();
        // opencode's config rides single-quoted inside the launch script.
        try t.expect(std.mem.indexOf(u8, json, "'") == null);
    }
}

test "pi models.json sends the thinking level as reasoning_effort, off as none" {
    // thinkingFormat "qwen" makes pi send only enable_thinking: low/medium never
    // reached the server and every turn thought unbounded.
    const entries = [_]Entry{.{ .id = "m1", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true }};
    const json = try piModelsJson(t.allocator, "http://127.0.0.1:11234", "", &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const mlx_p = parsed.value.object.get("providers").?.object.get("mlx").?.object;
    try t.expect(mlx_p.get("compat").?.object.get("thinkingFormat") == null);
    const m = mlx_p.get("models").?.array.items[0].object;
    const levels = m.get("thinkingLevelMap").?.object;
    try t.expectEqualStrings("none", levels.get("off").?.string);
    // pi offers xhigh/max only when the map names them, else clamps max to high.
    try t.expectEqualStrings("xhigh", levels.get("xhigh").?.string);
    try t.expectEqualStrings("max", levels.get("max").?.string);
}

test "pi settings.json merge scales compaction to the window and keeps the rest" {
    const existing =
        \\{"theme":"dark","defaultProvider":"mlx","compaction":{"enabled":false,"reserveTokens":1}}
    ;
    const json = try mergePiSettingsJson(t.allocator, existing, 24576);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try t.expectEqualStrings("dark", obj.get("theme").?.string);
    const c = obj.get("compaction").?.object;
    // The user's own enabled flag survives; the numbers are ours.
    try t.expectEqual(false, c.get("enabled").?.bool);
    try t.expectEqual(@as(i64, 10240), c.get("reserveTokens").?.integer);
    try t.expectEqual(@as(i64, 6144), c.get("keepRecentTokens").?.integer);

    // A big window keeps pi's own defaults (16384 / 20000); an empty file is fine.
    const big = try mergePiSettingsJson(t.allocator, "", 262144);
    defer t.allocator.free(big);
    const bp = try std.json.parseFromSlice(std.json.Value, t.allocator, big, .{});
    defer bp.deinit();
    const bc = bp.value.object.get("compaction").?.object;
    try t.expectEqual(@as(i64, 16384), bc.get("reserveTokens").?.integer);
    try t.expectEqual(@as(i64, 20000), bc.get("keepRecentTokens").?.integer);
}

test "fx settings merge owns providers.mlx-serve and keeps everything else" {
    const existing =
        \\{"provider":"gateway","models":{"gateway":"x/y"},"providers":{"other":{"protocol":"openai-chat-completions","base_url":"https://o/v1","auth":{"type":"none"}},"mlx-serve":{"base_url":"stale"}}}
    ;
    const entries = [_]Entry{
        .{ .id = "org/m1", .budget = .{ .context = 32768, .output = 16384 }, .vision = false, .loaded = true },
        .{ .id = "org/m2", .budget = .{ .context = 262144, .output = 65536 }, .vision = true, .loaded = false },
    };
    const json = try mergeFxSettingsJson(t.allocator, existing, "http://127.0.0.1:11234", &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    // The user's default provider and model stay theirs: a launch selects ours by env.
    try t.expectEqualStrings("gateway", obj.get("provider").?.string);
    try t.expectEqualStrings("x/y", obj.get("models").?.object.get("gateway").?.string);
    const providers = obj.get("providers").?.object;
    try t.expectEqualStrings("https://o/v1", providers.get("other").?.object.get("base_url").?.string);
    const ours = providers.get(fx_provider).?.object;
    try t.expectEqualStrings("openai-chat-completions", ours.get("protocol").?.string);
    try t.expectEqualStrings("http://127.0.0.1:11234/v1", ours.get("base_url").?.string);
    try t.expectEqualStrings("none", ours.get("auth").?.object.get("type").?.string);
    const m2 = ours.get("model_metadata").?.object.get("org/m2").?.object;
    try t.expectEqual(@as(i64, 262144), m2.get("context_window").?.integer);
    try t.expectEqual(@as(i64, 65536), m2.get("max_output_tokens").?.integer);
    try t.expectEqual(true, m2.get("supports_tool_use").?.bool);
    try t.expectEqual(true, m2.get("supports_vision").?.bool);
    try t.expectEqual(false, ours.get("model_metadata").?.object.get("org/m1").?.object.get("supports_vision").?.bool);
}

test "fx settings merge starts a missing file and never replaces one it cannot read" {
    const entries = [_]Entry{.{ .id = "m1", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true }};
    const fresh = try mergeFxSettingsJson(t.allocator, " \n", "http://x:1", &entries);
    defer t.allocator.free(fresh);
    try t.expect(std.mem.indexOf(u8, fresh, "\"mlx-serve\"") != null);
    try t.expectError(error.UnreadableFxSettings, mergeFxSettingsJson(t.allocator, "{\"provider\": ", "http://x:1", &entries));
    try t.expectError(error.UnreadableFxSettings, mergeFxSettingsJson(t.allocator, "[]", "http://x:1", &entries));
}

test "fx script selects our provider and model by env, never by a saved default" {
    try t.expectEqual(AgentKind.fx, AgentKind.fromName("fx").?);
    const script = try scriptFor(t.allocator, .fx, "http://x:1", false, "org/m1", FALLBACK_BUDGET, null, &.{"ask"});
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "export FX_PROVIDER=mlx-serve\nexport FX_MODEL=org/m1\nfx 'ask'\n") != null);
}

test "grok config: every chat model keyed by its id, helpers pinned to the launched model" {
    const entries = [_]Entry{
        .{ .id = "org/m1", .budget = .{ .context = 32768, .output = 16384 }, .vision = false, .loaded = true },
        .{ .id = "org/m2", .budget = .{ .context = 262144, .output = 65536 }, .vision = true, .loaded = false },
    };
    const toml = try grokConfigToml(t.allocator, "http://127.0.0.1:11234", "", "org/m2", &entries);
    defer t.allocator.free(toml);
    // An unknown helper model (grok-4.6) would reach the server and load its default.
    for ([_][]const u8{ "default", "session_summary", "image_description", "prompt_suggestion" }) |key| {
        const line = try std.fmt.allocPrint(t.allocator, "{s} = \"org/m2\"\n", .{key});
        defer t.allocator.free(line);
        try t.expect(std.mem.indexOf(u8, toml, line) != null);
    }
    try t.expect(std.mem.indexOf(u8, toml,
        \\[model."org/m1"]
        \\model = "org/m1"
        \\base_url = "http://127.0.0.1:11234/v1"
        \\name = "org/m1 (mlx-serve)"
        \\api_key = "mlx-serve"
        \\context_window = 32768
        \\max_completion_tokens = 16384
        \\supports_reasoning_effort = true
    ) != null);
    try t.expect(std.mem.indexOf(u8, toml, "context_window = 262144\nmax_completion_tokens = 65536\n") != null);
}

test "grok script rides a dedicated GROK_HOME" {
    try t.expectEqual(AgentKind.grok, AgentKind.fromName("grok").?);
    const script = try scriptFor(t.allocator, .grok, "http://x:1", false, "m1", FALLBACK_BUDGET, null, &.{"-c"});
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "export GROK_HOME=\"$HOME/.mlx-serve/grok\"\ngrok '-c'\n") != null);
}

test "opencode config: the model pinned, limit.output the compaction reserve, compaction scaled to its window" {
    // opencode never sends max_tokens; `limit.output` is only the room it keeps free before compacting,
    // and it compacts at context - max(min(output, 32000), buffer) with buffer defaulting to 20000.
    const entries = [_]Entry{
        .{ .id = "m0", .budget = budgetForContext(131072), .vision = false, .loaded = true },
        .{ .id = "m1", .budget = budgetForContext(24576), .vision = false, .loaded = true },
    };
    const json = try opencodeJson(t.allocator, "http://127.0.0.1:11234", false, &entries, "m1");
    defer t.allocator.free(json);
    const p = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer p.deinit();
    try t.expectEqualStrings("mlx/m1", p.value.object.get("model").?.string);
    const m1 = p.value.object.get("provider").?.object.get("mlx").?.object.get("models").?.object.get("m1").?.object;
    try t.expectEqual(@as(i64, 6144), m1.get("limit").?.object.get("output").?.integer);
    const c = p.value.object.get("compaction").?.object;
    try t.expectEqual(@as(i64, 6144), c.get("buffer").?.integer);
    try t.expectEqual(@as(i64, 6144), c.get("keep").?.object.get("tokens").?.integer);
    // opencode sends no reasoning_effort unless the model declares one: thinking stayed off.
    try t.expectEqualStrings("medium", m1.get("options").?.object.get("reasoningEffort").?.string);
    try t.expectEqualStrings("none", m1.get("variants").?.object.get("none").?.object.get("reasoningEffort").?.string);
    try t.expectEqualStrings("high", m1.get("variants").?.object.get("high").?.object.get("reasoningEffort").?.string);
}

test "aider metadata: litellm keys per openai/<id> entry" {
    const entries = [_]Entry{
        .{ .id = "m1", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true },
    };
    const json = try aiderMetadataJson(t.allocator, &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const row = parsed.value.object.get("openai/m1").?.object;
    try t.expectEqual(@as(i64, 4096), row.get("max_input_tokens").?.integer);
    try t.expectEqual(@as(i64, 1024), row.get("max_output_tokens").?.integer);
}

test "launch help lists both Codex aliases and accepts standalone help" {
    for ([_][]const u8{ "-h", "--help" }) |flag| {
        try t.expectError(error.Help, parseLaunchArgs(&.{flag}));
        try t.expectError(error.Help, parseLaunchArgs(&.{ "codex", flag }));
    }
    for ([_][]const u8{ "chatgpt", "codex-cli" }) |alias| {
        try t.expect(std.mem.indexOf(u8, AgentKind.names, alias) != null);
    }
}

test "launch args: passthrough after --, unknown agent named, url trailing slash trimmed" {
    const parsed = try parseLaunchArgs(&.{ "codex", "--url", "http://x:1/", "--print", "--", "resume", "-a" });
    try t.expectEqual(AgentKind.codex, parsed.kind);
    try t.expectEqualStrings("http://x:1", parsed.url.?);
    try t.expect(parsed.print_only);
    try t.expectEqual(@as(usize, 2), parsed.extras.len);
    try t.expectEqualStrings("resume", parsed.extras[0]);
    try t.expectError(error.UnknownAgent, parseLaunchArgs(&.{"cursor"}));
    try t.expectError(error.UnknownAgent, parseLaunchArgs(&.{"opencode2"}));
    try t.expectEqual(AgentKind.codex, (try parseLaunchArgs(&.{"chatgpt"})).kind);
    try t.expectEqual(AgentKind.codex, (try parseLaunchArgs(&.{"codex-cli"})).kind);
}

test "script assembly: extras are shell-quoted onto the invocation line" {
    const script = try scriptFor(t.allocator, .codex, "http://x:1", false, "m1", .{ .context = 4096, .output = 1024 }, null, &.{ "resume", "it's" });
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "\"$CODEX_BIN\" -c 'model=\"m1\"'") != null);
    try t.expect(std.mem.indexOf(u8, script, "codex_launch 'resume' 'it'\\''s'") != null);
    try t.expect(std.mem.indexOf(u8, script, "CODEX_HOME") == null);
}

test "codex script falls back to the desktop app's bundled CLI (ChatGPT.app rebrand)" {
    const script = try scriptFor(t.allocator, .codex, "http://x:1", false, "m1", .{ .context = 4096, .output = 1024 }, null, &.{});
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "/Applications/ChatGPT.app") != null);
    try t.expect(std.mem.indexOf(u8, script, "/Applications/Codex.app") != null);
    try t.expect(std.mem.indexOf(u8, script, "$HOME/Applications") != null);
    try t.expect(std.mem.indexOf(u8, script, "\"Contents/Resources/codex-cli/bin/codex\"") != null);
    try t.expect(std.mem.indexOf(u8, script, "\"Contents/Resources/codex\"") != null);
    // Never exec an empty resolution — refuse with the install hint.
    try t.expect(std.mem.indexOf(u8, script, "exit 127") != null);
    try t.expect(std.mem.indexOf(u8, script, "\ncodex_launch() { \"$CODEX_BIN\"") != null);
}

test "opencode script pins the model in its inline config and starts standalone" {
    const cfg = "{\"provider\":{}}";
    const script = try scriptFor(t.allocator, .opencode, "http://127.0.0.1:11234", false, "m1", .{ .context = 4096, .output = 1024 }, cfg, &.{ "resume", "it's" });
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "export OPENCODE_CONFIG_CONTENT='{\"provider\":{}}'\nopencode --standalone 'resume' 'it'\\''s'") != null);
    try t.expect(std.mem.indexOf(u8, script, "--model") == null);
    try t.expect(std.mem.indexOf(u8, script, "XDG_CONFIG_HOME") == null);
}

test "claude script keeps a slow local turn on one streamed request" {
    const script = try scriptFor(t.allocator, .claude, "http://x:1", false, "m1", budgetForContext(786432), null, &.{});
    defer t.allocator.free(script);
    for ([_][]const u8{
        "export CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1\n",
        "export API_TIMEOUT_MS=3600000\n",
        "export CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS=1800000\n",
        "export CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000\n",
        "export CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS=1800000\n",
    }) |line| try t.expect(std.mem.indexOf(u8, script, line) != null);
}

test "claude script declares the advertised context window (CLAUDE_CODE_MAX_CONTEXT_TOKENS)" {
    // Claude Code assumes 200k outside its catalog; CLAUDE_CODE_MAX_CONTEXT_TOKENS is the override.
    const script = try scriptFor(t.allocator, .claude, "http://x:1", false, "m1", budgetForContext(786432), null, &.{});
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "export CLAUDE_CODE_MAX_CONTEXT_TOKENS=786432") != null);
    try t.expect(std.mem.indexOf(u8, script, "export CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536") != null);
    try t.expect(std.mem.indexOf(u8, script, " --model m1\n") != null);

    // An unknown context is not a claim: omit the export rather than pin a
    // number the server never advertised.
    const unknown = try scriptFor(t.allocator, .claude, "http://x:1", false, "m1", .{ .context = 0, .output = 8192 }, null, &.{});
    defer t.allocator.free(unknown);
    try t.expect(std.mem.indexOf(u8, unknown, "CLAUDE_CODE_MAX_CONTEXT_TOKENS") == null);
    try t.expect(std.mem.indexOf(u8, unknown, "export CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192") != null);
}

test "skill install: writes a missing skill, keeps an edited one, links the agent's skills dir" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];

    try tmp.dir.createDirPath(io, "skills/mlx-serve");
    try tmp.dir.writeFile(io, .{ .sub_path = "skills/mlx-serve/SKILL.md", .data = "edited" });
    try installSkill(t.allocator, io, root, .pi);
    try installSkill(t.allocator, io, root, .claude);

    var got: [64]u8 = undefined;
    try t.expectEqualStrings("edited", try tmp.dir.readFile(io, "pi/skills/mlx-serve/SKILL.md", &got));
    try t.expectEqualStrings("edited", try tmp.dir.readFile(io, "claude/plugin/skills/mlx-serve/SKILL.md", &got));
    const media = try tmp.dir.readFileAlloc(io, "skills/mlx-serve/media.md", t.allocator, .limited(1 << 20));
    defer t.allocator.free(media);
    try t.expect(std.mem.indexOf(u8, media, "/v1/images/generations") != null);
    _ = try tmp.dir.statFile(io, "claude/plugin/.claude-plugin/plugin.json", .{});
}

test "launch scripts point every agent at the skill and export MLX_SERVE_URL" {
    const b = Budget{ .context = 65536, .output = 8192 };
    const claude = try scriptFor(t.allocator, .claude, "http://x:1", false, "m1", b, null, &.{});
    defer t.allocator.free(claude);
    try t.expect(std.mem.indexOf(u8, claude, "export MLX_SERVE_URL='http://x:1'\n") != null);
    try t.expect(std.mem.indexOf(u8, claude, "claude --plugin-dir \"$HOME/.mlx-serve/claude/plugin\" --model m1") != null);

    const entries = [_]Entry{.{ .id = "m1", .budget = b, .vision = false, .loaded = true }};
    const oc = try opencodeJson(t.allocator, "http://x:1", false, &entries, "m1");
    defer t.allocator.free(oc);
    try t.expect(std.mem.indexOf(u8, oc, "\"skills\": {\"paths\": [\"~/.mlx-serve/skills/mlx-serve\"]}") != null);
}

test "zcode config escapes arbitrary model ids and declares server budgets and wire maps" {
    const entries = [_]Entry{
        .{ .id = "org/model\"quoted", .budget = .{ .context = 98304, .output = 49152 }, .vision = true, .loaded = false },
        .{ .id = "glm-native", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true },
    };
    const json = try zcodeConfigJson(t.allocator, "http://127.0.0.1:11234", "", entries[0].id, &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const config = parsed.value.object.get("config").?.object;
    try t.expectEqualStrings(entries[0].id, config.get("defaultModelSelection").?.object.get("modelId").?.string);
    const provider = config.get("providerConfigRules").?.object.get("providerRules").?.array.items[0].object;
    try t.expectEqualStrings("mlx-serve", provider.get("providerName").?.string);
    try t.expectEqualStrings("http://127.0.0.1:11234/v1", provider.get("config").?.object.get("api").?.object.get("baseUrl").?.string);
    const rules = config.get("modelConfigRules").?.object.get("providerModelRules").?.array.items;
    try t.expectEqual(@as(usize, 2), rules.len);
    const m = rules[0].object.get("config").?.object;
    try t.expectEqual(@as(i64, 98304), m.get("properties").?.object.get("contextWindow").?.integer);
    try t.expectEqualStrings("{\"max_tokens\": maxOutputTokens}", m.get("optionSpecs").?.object.get("maxOutputTokens").?.object.get("map").?.string);
    const script = try scriptFor(t.allocator, .zcode, "http://127.0.0.1:11234", false, entries[0].id, entries[0].budget, null, &.{ "--prompt", "it's a prompt" });
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "ZCODE_PERSONAL_PROVIDER_CONFIG_FILE") != null);
    try t.expect(std.mem.indexOf(u8, script, "zcode '--prompt' 'it'\\''s a prompt'") != null);
}

test "pickEntry: the asked model or nothing, else the first loaded row, else the first" {
    const b = FALLBACK_BUDGET;
    const entries = [_]Entry{
        .{ .id = "a", .budget = b, .vision = false, .loaded = false },
        .{ .id = "b", .budget = b, .vision = false, .loaded = true },
    };
    try t.expectEqualStrings("a", pickEntry(&entries, "a").?.id);
    try t.expect(pickEntry(&entries, "zz") == null);
    try t.expectEqualStrings("b", pickEntry(&entries, null).?.id);
    try t.expectEqualStrings("a", pickEntry(entries[0..1], null).?.id);
    try t.expect(pickEntry(&.{}, null) == null);
}

test "served launch script writes the agent's files, keeps an edited skill, and runs on the terminal" {
    const b = Budget{ .context = 65536, .output = 8192 };
    const entries = [_]Entry{.{ .id = "m1", .budget = b, .vision = false, .loaded = true }};
    const s = try remoteScript(t.allocator, .pi, "http://h:1", "m1", b, &entries);
    defer t.allocator.free(s);
    try t.expect(std.mem.startsWith(u8, s, "#!/bin/sh\n"));
    try t.expect(std.mem.indexOf(u8, s, "[ -e \"$HOME/.mlx-serve/skills/mlx-serve/SKILL.md\" ] || cat > \"$HOME/.mlx-serve/skills/mlx-serve/SKILL.md\" <<'MLX_SERVE_EOF'\n") != null);
    try t.expect(std.mem.indexOf(u8, s, "ln -s \"$HOME/.mlx-serve/skills/mlx-serve\" \"$HOME/.mlx-serve/pi/skills/mlx-serve\"\n") != null);
    try t.expect(std.mem.indexOf(u8, s, "\ncat > \"$HOME/.mlx-serve/pi/models.json\" <<'MLX_SERVE_EOF'\n") != null);
    try t.expect(std.mem.indexOf(u8, s, "\"baseUrl\": \"http://h:1/v1\"") != null);
    // The served script cannot read the settings it would merge into: an existing file is kept.
    try t.expect(std.mem.indexOf(u8, s, "\n[ -e \"$HOME/.mlx-serve/pi/settings.json\" ] || cat > \"$HOME/.mlx-serve/pi/settings.json\"") != null);
    try t.expect(std.mem.indexOf(u8, s, "pi --provider mlx --model m1") != null);
    try t.expect(std.mem.endsWith(u8, s, "then exec \"$login\" -l -c \"$s\" 0<&2; elif [ -t 1 ]; then exec \"$login\" -l -c \"$s\" 0<&1; elif (: </dev/tty) 2>/dev/null; then exec \"$login\" -l -c \"$s\" </dev/tty; fi; fi\nexec \"$login\" -l -c \"$s\"\n"));
}

test "served opencode script pins the model and starts standalone, writing no config file" {
    const b = Budget{ .context = 65536, .output = 8192 };
    const entries = [_]Entry{.{ .id = "m1", .budget = b, .vision = false, .loaded = true }};
    const s = try remoteScript(t.allocator, .opencode, "http://h:1", "m1", b, &entries);
    defer t.allocator.free(s);
    try t.expect(std.mem.indexOf(u8, s, "\nopencode --standalone\n'") != null);
    try t.expect(std.mem.indexOf(u8, s, "\"model\": \"mlx/m1\"") != null);
    try t.expect(std.mem.indexOf(u8, s, "--version") == null);
    try t.expect(std.mem.indexOf(u8, s, ".mlx-serve/opencode") == null);
}

test "a model id with shell or JSON bytes stays one value in the claude and opencode scripts" {
    const id = "x'\"$(touch p)";
    const b = Budget{ .context = 65536, .output = 8192 };
    const entries = [_]Entry{.{ .id = id, .budget = b, .vision = false, .loaded = true }};
    const claude = try scriptFor(t.allocator, .claude, "http://h:1", false, id, b, null, &.{});
    defer t.allocator.free(claude);
    try t.expect(std.mem.indexOf(u8, claude, "export ANTHROPIC_DEFAULT_OPUS_MODEL='x'\\''\"$(touch p)'\n") != null);
    try t.expect(std.mem.indexOf(u8, claude, "export CLAUDE_CODE_SUBAGENT_MODEL='x'\\''\"$(touch p)'\n") != null);

    const json = try opencodeJson(t.allocator, "http://h:1", false, &entries, id);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    try t.expectEqualStrings("mlx/" ++ id, parsed.value.object.get("model").?.string);
    try t.expect(parsed.value.object.get("provider").?.object.get("mlx").?.object.get("models").?.object.get(id) != null);

    const oc = try scriptFor(t.allocator, .opencode, "http://h:1", false, id, b, json, &.{});
    defer t.allocator.free(oc);
    try t.expect(std.mem.indexOf(u8, oc, "\"model\": \"mlx/x'\\''\\\"$(touch p)\"") != null);
}

test "served launch script refuses a file that would end its heredoc" {
    var out = std.ArrayList(u8).empty;
    defer out.deinit(t.allocator);
    try t.expectError(error.HeredocCollision, appendHeredoc(&out, t.allocator, "x/y", "a\nMLX_SERVE_EOF\nb", false));
}

test "only the console's agents are web-launchable" {
    for ([_]AgentKind{ .claude, .pi, .omp, .opencode, .grok }) |k| try t.expect(webLaunchable(k));
    for ([_]AgentKind{ .codex, .hermes, .aider, .fx, .zcode }) |k| try t.expect(!webLaunchable(k));
}

test "loginShellFor: the user's own POSIX shell binary, else zsh on macOS, else bash, else sh" {
    try std.testing.expectEqualStrings("/opt/homebrew/bin/bash", loginShellFor("/opt/homebrew/bin/bash", true, true));
    try std.testing.expectEqualStrings("/bin/zsh", loginShellFor("/bin/zsh", false, false));
    // fish and nushell cannot parse the POSIX script body: macOS keeps zsh (~/.zprofile's PATH).
    try std.testing.expectEqualStrings("/bin/zsh", loginShellFor("/opt/homebrew/bin/fish", true, true));
    try std.testing.expectEqualStrings("bash", loginShellFor("/usr/bin/fish", false, true));
    try std.testing.expectEqualStrings("sh", loginShellFor(null, false, false));
}

/// A key with every character the formats treat specially.
const nasty_key = "!a'b\"c\\d$HOME e#f";

fn jsonField(v: std.json.Value, path: []const []const u8) ?std.json.Value {
    var cur = v;
    for (path) |p| cur = switch (cur) {
        .object => |o| o.get(p) orelse return null,
        .array => |a| if (a.items.len > 0) a.items[0] else return null,
        else => return null,
    };
    return cur;
}

test "launch --api-key: every agent carries the server's key, keyless stays the placeholder" {
    const b: Budget = .{ .context = 65536, .output = 8192 };
    const claude = try scriptFor(t.allocator, .claude, "http://x:1", true, "m1", b, null, &.{});
    defer t.allocator.free(claude);
    // The script rides the login shell's argv, so it names the key and never holds it.
    try t.expect(std.mem.indexOf(u8, claude, "export ANTHROPIC_AUTH_TOKEN=\"$MLX_SERVE_API_KEY\"\n") != null);
    const aider = try scriptFor(t.allocator, .aider, "http://x:1", true, "m1", b, null, &.{});
    defer t.allocator.free(aider);
    try t.expect(std.mem.indexOf(u8, aider, "export OPENAI_API_KEY=\"$MLX_SERVE_API_KEY\"\naider --model") != null);
    const codex = try scriptFor(t.allocator, .codex, "http://x:1", true, "m1", b, null, &.{});
    defer t.allocator.free(codex);
    try t.expect(std.mem.indexOf(u8, codex, "-c 'model_providers.mlx.env_key=\"MLX_SERVE_API_KEY\"'") != null);
    const keyless = try scriptFor(t.allocator, .claude, "http://x:1", false, "m1", b, null, &.{});
    defer t.allocator.free(keyless);
    try t.expect(std.mem.indexOf(u8, keyless, "MLX_SERVE_API_KEY") == null);
    try t.expect(std.mem.indexOf(u8, keyless, "export ANTHROPIC_AUTH_TOKEN=mlx-serve\nexport CLAUDE_CODE_ATTRIBUTION_HEADER=0\n") != null);
    const omp = try ompModelsYml(t.allocator, "http://x:1", "k", &.{});
    defer t.allocator.free(omp);
    // omp resolves a bare env var name (and runs `!cmd`), so a keyed launch names ours.
    try t.expect(std.mem.indexOf(u8, omp, "apiKey: MLX_SERVE_API_KEY\n") != null);
    const parsed = try parseLaunchArgs(&.{ "claude", "--api-key", "s3cret" });
    try t.expectEqualStrings("s3cret", parsed.api_key.?);
}

test "launch --api-key: the agent reads the key verbatim from the environment the shell inherits" {
    const b: Budget = .{ .context = 65536, .output = 8192 };
    const claude = try scriptFor(t.allocator, .claude, "http://x:1", true, "m1", b, null, &.{});
    defer t.allocator.free(claude);
    const head = claude[0 .. std.mem.indexOf(u8, claude, "claude --plugin-dir").?];
    // Stands in for the environment cmdLaunch sets with env.set.
    var set = std.ArrayList(u8).empty;
    defer set.deinit(t.allocator);
    try set.appendSlice(t.allocator, "MLX_SERVE_API_KEY=");
    try appendQuoted(&set, t.allocator, nasty_key);
    try set.appendSlice(t.allocator, "; export MLX_SERVE_API_KEY\n");
    const probe = try std.mem.concat(t.allocator, u8, &.{ set.items, head, "printf '%s' \"$ANTHROPIC_AUTH_TOKEN\"" });
    defer t.allocator.free(probe);
    const r = try std.process.run(t.allocator, t.io, .{ .argv = &.{ "/bin/sh", "-c", probe } });
    defer t.allocator.free(r.stdout);
    defer t.allocator.free(r.stderr);
    try t.expectEqualStrings(nasty_key, r.stdout);
}

test "launch --api-key: no generated argv holds the key" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // curl reads a keyed request's header from stdin.
    const keyed = try curlArgv(a, &.{ "-fsS", "-m", "5" }, "http://x:1/v1/models", true);
    try t.expectEqualStrings("@-", keyed[keyed.len - 2]);
    const keyless = try curlArgv(a, &.{ "-fsS", "-m", "5" }, "http://x:1/v1/models", false);
    try t.expect(std.mem.indexOf(u8, keyless[keyless.len - 2], "@-") == null);
    // The `-c` script cmdLaunch hands the login shell, opencode's inline config included, holds no
    // planted key for any agent.
    const entries = [_]Entry{.{ .id = "m1", .budget = .{ .context = 65536, .output = 8192 }, .vision = false, .loaded = true }};
    for (std.enums.values(AgentKind)) |kind| {
        const script = try launchScript(a, kind, "http://x:1", nasty_key, "m1", entries[0].budget, &entries, &.{});
        try t.expect(std.mem.indexOf(u8, script, nasty_key) == null);
        try t.expect(std.mem.indexOf(u8, script, "'b\"c") == null); // nor a fragment of it
    }
}

test "launch --api-key: each config file holds the key in its own syntax" {
    const a = t.allocator;
    const entries = [_]Entry{.{ .id = "m1", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true }};
    // pi reads `!cmd` and `$VAR` in a key; its escapes keep the key literal.
    const lit = try piLiteral(a, "!x$y");
    defer a.free(lit);
    try t.expectEqualStrings("$!x$$y", lit);
    const want_pi = try piLiteral(a, nasty_key);
    defer a.free(want_pi);
    const pi = try piModelsJson(a, "http://x:1", nasty_key, &entries);
    defer a.free(pi);
    const pi_v = try std.json.parseFromSlice(std.json.Value, a, pi, .{});
    defer pi_v.deinit();
    try t.expectEqualStrings(want_pi, jsonField(pi_v.value, &.{ "providers", "mlx", "apiKey" }).?.string);
    const oc = try opencodeJson(a, "http://x:1", true, &entries, "m1");
    defer a.free(oc);
    const oc_v = try std.json.parseFromSlice(std.json.Value, a, oc, .{});
    defer oc_v.deinit();
    try t.expectEqualStrings("{env:MLX_SERVE_API_KEY}", jsonField(oc_v.value, &.{ "provider", "mlx", "options", "apiKey" }).?.string);
    const zc = try zcodeConfigJson(a, "http://x:1", nasty_key, "m1", &entries);
    defer a.free(zc);
    const zc_v = try std.json.parseFromSlice(std.json.Value, a, zc, .{});
    defer zc_v.deinit();
    try t.expectEqualStrings(nasty_key, jsonField(zc_v.value, &.{ "config", "providerConfigRules", "providerRules", "0", "config", "access", "apiKey" }).?.string);
    const quoted = "\"!a'b\\\"c\\\\d$HOME e#f\"";
    const toml = try grokConfigToml(a, "http://x:1", nasty_key, "m1", &entries);
    defer a.free(toml);
    try t.expect(std.mem.indexOf(u8, toml, "api_key = " ++ quoted ++ "\n") != null);
    const yaml = try hermesConfigYaml(a, "http://x:1", nasty_key, "m1", &entries);
    defer a.free(yaml);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, yaml, "api_key: " ++ quoted ++ "\n"));
    // python-dotenv expands `${VAR}` outside single quotes.
    for ([_][2][]const u8{ .{ "", "mlx-serve" }, .{ "a b$c", "'a b$c'" }, .{ "a'b", "\"a'b\"" } }) |c| {
        const dotenv = try hermesEnvFile(a, "http://x:1", c[0]);
        defer a.free(dotenv);
        const line = try std.mem.concat(a, u8, &.{ "\nOPENAI_API_KEY=", c[1], "\n" });
        defer a.free(line);
        try t.expect(std.mem.endsWith(u8, dotenv, line));
    }
}

test "launch --api-key: files holding the key are owner-only" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const b: Budget = .{ .context = 4096, .output = 1024 };
    for ([_]AgentKind{ .pi, .hermes, .zcode, .grok }) |kind| {
        for (try configFiles(arena.allocator(), null, kind, "http://x:1", "k", "m1", b, &.{})) |f| {
            if (std.mem.endsWith(u8, f.path, "settings.json")) continue; // pi's settings hold no key
            try t.expect(f.private);
        }
        for (try configFiles(arena.allocator(), null, kind, "http://x:1", "", "m1", b, &.{})) |f| try t.expect(!f.private);
    }
}
