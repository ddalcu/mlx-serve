//! parseModelFromBody; RequestModel, aliases, resolveRequestModelId, query parsing

const std = @import("std");
const model_registry_mod = @import("../registry/registry.zig");
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const glp = @import("../../sdk/weights/glp.zig");
const multipart = @import("../http/multipart.zig");
const model_settings_mod = @import("../registry/model_settings.zig");
const lora_stack = @import("../../sdk/weights/lora.zig");
const testing = std.testing;

const ollamaResolveRegistryId = @import("ollama_routes.zig").ollamaResolveRegistryId;

/// Plan 05 — extract the `"model":"..."` value from a JSON request body
/// without doing a full parse. Returns a borrowed slice into `body` (valid
/// until the body buffer is freed) or null if the field is missing or
/// malformed. Used by `handleConnection` to route each POST to the right
/// LoadedModel before invoking the handler.
///
/// Cheap (single linear scan, ~tens of nanoseconds for typical bodies);
/// the per-handler full JSON parse runs immediately after and rejects any
/// truly malformed body, so robustness here is fine.
pub fn parseModelFromBody(body: []const u8) ?[]const u8 {
    var idx: usize = 0;
    while (idx < body.len) {
        const key_start = std.mem.indexOfPos(u8, body, idx, "\"model\"") orelse return null;
        // Must be JSON object key: preceded by `{` or `,` (skipping whitespace).
        var prev = key_start;
        while (prev > 0) {
            prev -= 1;
            const c = body[prev];
            if (c == ' ' or c == '\t' or c == '\n' or c == '\r') continue;
            if (c == '{' or c == ',') break;
            // Not a top-level key — keep searching after this match.
            idx = key_start + 1;
            return parseModelFromBody(body[idx..]);
        }
        // Skip past the key + the colon.
        var pos = key_start + "\"model\"".len;
        while (pos < body.len and (body[pos] == ' ' or body[pos] == '\t')) pos += 1;
        if (pos >= body.len or body[pos] != ':') return null;
        pos += 1;
        while (pos < body.len and (body[pos] == ' ' or body[pos] == '\t' or body[pos] == '\n' or body[pos] == '\r')) pos += 1;
        if (pos >= body.len) return null;
        // Accept "string" only — null/numbers/etc fall back to default.
        if (body[pos] != '"') return null;
        pos += 1;
        const val_start = pos;
        while (pos < body.len and body[pos] != '"') {
            if (body[pos] == '\\' and pos + 1 < body.len) pos += 1; // skip escape
            pos += 1;
        }
        if (pos >= body.len) return null;
        return body[val_start..pos];
    }
    return null;
}

pub const RequestModel = union(enum) {
    /// A registered id, or "" / "mlx-serve" (the default), passed through.
    id: []const u8,
    /// Not registered: dispatch serves the default so SDK names like "gpt-4" work (404 under `--strict-model-ids`).
    unknown_name,
    /// An absolute path no entry lives at.
    unknown_path,
};

/// Model Settings aliases, parsed once and re-read when the file changes.
pub var g_model_aliases_path: [std.fs.max_path_bytes]u8 = undefined;

pub var g_model_aliases: model_settings_mod.Cache = .{ .path = "" };

/// Which model a request's `model` field names: an id, a path, a Model Settings
/// alias, then on `/api/` the untagged alias and Ollama's short name. Dispatch,
/// the LAN gate, load, unload and `/api/show` all read this. The registry is
/// NOT locked here.
pub fn resolveRequestModelId(registry: *ModelRegistry, aliases: *model_settings_mod.Cache, id: []const u8, path: []const u8) RequestModel {
    if (id.len == 0 or std.mem.eql(u8, id, "mlx-serve")) return .{ .id = id };
    if (registry.peek(id)) |e| return .{ .id = e.id };
    // A path is never an SDK marketing name, and a default-model answer to it
    // would serve a pack that failed to load with another model's weights.
    if (std.fs.path.isAbsolute(id)) {
        if (registry.peekByPath(id)) |e| return .{ .id = e.id };
        return .unknown_path;
    }
    const ollama = std.mem.startsWith(u8, path, "/api/");
    const untagged = if (ollama) id[0 .. std.mem.lastIndexOfScalar(u8, id, ':') orelse id.len] else id;
    // A `--lora-module` alias serves through its base model's entry (one resident base); the request's
    // adapter rides the client string (`serverAdapterId`) to the slot, not this resolution. An Ollama
    // client tags the alias (`pi:latest`), so both spellings name it.
    for ([_][]const u8{ id, untagged }) |n| {
        if (lora_stack.serverAliasBase(n)) |base| {
            if (registry.peekByPath(base)) |e| return .{ .id = e.id };
            if (registry.peek(base)) |e| return .{ .id = e.id };
            return .unknown_path;
        }
    }
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    for ([_][]const u8{ id, untagged }) |n| {
        if (aliases.pathForAlias(registry.io, n, &buf)) |p| if (registry.peekByPath(p)) |e| return .{ .id = e.id };
    }
    if (ollama) if (ollamaResolveRegistryId(registry.io, registry, id)) |r| return .{ .id = r };
    return .unknown_name;
}

/// What a model id ends with to name the model's GLP-steered variant (`qwen4+glp`).
pub const glp_suffix = "+glp";

/// The model a `+glp` id names, null for any other id. An Ollama client tags the name it sends
/// (`qwen4+glp:latest`), so on `/api/` the tag-stripped form names it too.
pub fn glpBase(id: []const u8, path: []const u8) ?[]const u8 {
    const untagged = if (std.mem.startsWith(u8, path, "/api/")) id[0 .. std.mem.lastIndexOfScalar(u8, id, ':') orelse id.len] else id;
    for ([_][]const u8{ id, untagged }) |n| {
        if (n.len > glp_suffix.len and std.mem.endsWith(u8, n, glp_suffix)) return n[0 .. n.len - glp_suffix.len];
    }
    return null;
}

/// Whether `entry` serves its `+glp` variant: the launch's `--glp` on it, or a saved vector that is enabled. A resident
/// model needs the vector its load armed (one saved after the load arms on the next); an unloaded one, the file on disk.
pub fn glpOffered(io: std.Io, aliases: *model_settings_mod.Cache, entry: *const LoadedModel) bool {
    const origin = glp.armedOrigin(entry.path);
    if (origin == .launch) return true;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = aliases.glpPathFor(io, .{ .path = entry.path, .real = entry.real_path }, &buf) orelse return false;
    if (entry.state == .ready) return origin != null;
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// The adapter a client string selects (`--lora-module` alias → its id, else 0).
///
/// An Ollama client tags the name it sends, so the tag-stripped form names the alias too; on an
/// OpenAI-style path a colon belongs to the id itself, so only the exact spelling can select one.
pub fn adapterIdFor(registry: *ModelRegistry, id: []const u8, path: []const u8) u64 {
    const ollama = std.mem.startsWith(u8, path, "/api/");
    const untagged = if (ollama) id[0 .. std.mem.lastIndexOfScalar(u8, id, ':') orelse id.len] else id;
    // A real model id wins, matching the resolve order: a request for an id the registry knows
    // serves that entry, so an equal alias never claims it off the raw string.
    for ([_][]const u8{ id, untagged }) |n| if (registry.peek(n) != null) return 0;
    return lora_stack.serverAdapterId(untagged);
}

/// The requested model id from a request body of EITHER shape.
///
/// Every endpoint we serve takes JSON except `/v1/images/edits`, which is
/// `multipart/form-data` — and model resolution runs BEFORE that route
/// translates the form to JSON, so a JSON-only scan reads no id and the request
/// silently falls back to the default model. Live via Open WebUI:
/// an edit naming a Mage-Flow model ran against the default CHAT model and 400'd
/// "Target model does not support this media modality"; on a headless boot with
/// no default it 503'd "No default model configured" instead. Both existing edit
/// tests boot with `--model <the image model>`, so the default was always the
/// right one and neither could see it.
///
/// Every consumer of the requested id must go through here, so the LAN gate and
/// dispatch can't disagree about which model a request names.
/// `?model=<id>` for bodiless GETs (`/props`), percent-decoded into `buf`.
pub fn queryModel(buf: []u8, raw_path: []const u8) ?[]const u8 {
    return queryDecoded(buf, raw_path, "model");
}

/// A non-empty query parameter, percent-decoded into `buf`.
pub fn queryDecoded(buf: []u8, raw_path: []const u8, name: []const u8) ?[]const u8 {
    const q = raw_path[(std.mem.indexOfScalar(u8, raw_path, '?') orelse return null) + 1 ..];
    return percentDecoded(buf, pairValue(q, '&', name) orelse return null);
}

/// The raw value of `name=` in a `sep`-separated list: a query string, a form body, a Cookie header.
pub fn pairValue(list: []const u8, sep: u8, name: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, list, sep);
    while (it.next()) |raw| {
        const kv = std.mem.trim(u8, raw, " ");
        if (kv.len <= name.len + 1 or !std.mem.startsWith(u8, kv, name) or kv[name.len] != '=') continue;
        return kv[name.len + 1 ..];
    }
    return null;
}

pub fn percentDecoded(buf: []u8, v: []const u8) ?[]const u8 {
    if (v.len > buf.len) return null;
    @memcpy(buf[0..v.len], v);
    return std.Uri.percentDecodeInPlace(buf[0..v.len]);
}

pub fn parseModelFromRequest(body: []const u8, content_type: []const u8) ?[]const u8 {
    if (multipart.boundaryFromContentType(content_type)) |boundary| {
        var it = multipart.Iterator.init(body, boundary) catch return null;
        // A form that carries its JSON body as a `request` part (`/v1/systemone/image`) names it there, unless a
        // `model` part does.
        var in_request: ?[]const u8 = null;
        while (it.next()) |part| {
            if (std.mem.eql(u8, part.name, "model") and part.data.len > 0) return part.data;
            if (std.mem.eql(u8, part.name, "request")) in_request = parseModelFromBody(part.data);
        }
        return in_request;
    }
    return parseModelFromBody(body);
}

// ── tests ──

test "resolveRequestModelId: an alias names its model; an id beats it; /api/ strips the tag" {
    const a = std.testing.allocator;
    const reg = try ModelRegistry.init(a, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("org/Qwen3.6-27B-4bit", "/m/q", 1);
    _ = try reg.registerStub("qwen", "/m/other", 1);
    _ = try reg.registerStub("gemma-4-e4b-it-4bit", "/m/g", 1);
    var aliases: model_settings_mod.Cache = .{ .path = "", .settings = try model_settings_mod.parse(a,
        \\{"/m/q/": {"alias": "q"}, "/m/g": {"alias": "qwen"}, "/m/gone": {"alias": "ghost"}}
    ) };
    defer aliases.deinit();
    const chat = "/v1/chat/completions";
    try std.testing.expectEqualStrings("org/Qwen3.6-27B-4bit", resolveRequestModelId(reg, &aliases, "q", chat).id);
    try std.testing.expectEqualStrings("qwen", resolveRequestModelId(reg, &aliases, "qwen", chat).id);
    try std.testing.expectEqualStrings("org/Qwen3.6-27B-4bit", resolveRequestModelId(reg, &aliases, "q:latest", "/api/chat").id);
    try std.testing.expect(resolveRequestModelId(reg, &aliases, "q:latest", chat) == .unknown_name);
    // An alias for a path nothing registered falls back like any unknown name.
    try std.testing.expect(resolveRequestModelId(reg, &aliases, "ghost", chat) == .unknown_name);
    try std.testing.expect(resolveRequestModelId(reg, &aliases, "gpt-4", chat) == .unknown_name);
}

test "resolveRequestModelId: a --lora-module alias resolves through its base, the tag keeps working" {
    const a = std.testing.allocator;
    const reg = try ModelRegistry.init(a, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("org/Inkling-2-Mini", "/m/inkling", 1);
    var aliases: model_settings_mod.Cache = .{ .path = "" };
    defer aliases.deinit();

    lora_stack.setLaunch("/m/inkling", null, &.{.{ .alias = "pi", .path = "/adapters/pi", .id = 42 }});
    defer lora_stack.setLaunch("", null, &.{});
    const chat = "/v1/chat/completions";
    try std.testing.expectEqualStrings("org/Inkling-2-Mini", resolveRequestModelId(reg, &aliases, "pi", chat).id);
    try std.testing.expectEqualStrings("org/Inkling-2-Mini", resolveRequestModelId(reg, &aliases, "pi:latest", "/api/chat").id);
    // The adapter rides the same rule: a tagged Ollama name still selects it, a tagged OpenAI
    // name does not (there a colon belongs to the id).
    try std.testing.expectEqual(@as(u64, 42), adapterIdFor(reg, "pi", chat));
    try std.testing.expectEqual(@as(u64, 42), adapterIdFor(reg, "pi:latest", "/api/chat"));
    try std.testing.expectEqual(@as(u64, 0), adapterIdFor(reg, "pi:latest", chat));
    try std.testing.expectEqual(@as(u64, 0), adapterIdFor(reg, "org/Inkling-2-Mini", chat));
    // A real model id wins over an equal alias: the resolution serves that id, so a request for it
    // rides vanilla — the adapter id never claims it off the raw string.
    lora_stack.setLaunch("/m/inkling", null, &.{.{ .alias = "qwen3", .path = "/adapters/q", .id = 42 }});
    defer lora_stack.setLaunch("", null, &.{});
    _ = try reg.registerStub("qwen3", "/m/qwen3", 1);
    try std.testing.expectEqual(@as(u64, 0), adapterIdFor(reg, "qwen3", chat));
    try std.testing.expectEqualStrings("qwen3", resolveRequestModelId(reg, &aliases, "qwen3", chat).id);

    // The base's own id and an unknown name are untouched by the launch.
    try std.testing.expectEqualStrings("org/Inkling-2-Mini", resolveRequestModelId(reg, &aliases, "org/Inkling-2-Mini", chat).id);
    try std.testing.expect(resolveRequestModelId(reg, &aliases, "other", chat) == .unknown_name);
    // An alias whose base left the registry: unknown path, not the default model.
    lora_stack.setLaunch("/m/gone", null, &.{.{ .alias = "pi", .path = "/adapters/pi" }});
    try std.testing.expect(resolveRequestModelId(reg, &aliases, "pi", chat) == .unknown_path);
}

test "glpBase: a +glp id names its base, on /api/ under an Ollama tag too; any other id names none" {
    const chat = "/v1/chat/completions";
    try std.testing.expectEqualStrings("qwen4", glpBase("qwen4+glp", chat).?);
    try std.testing.expectEqualStrings("org/Qwen4-8bit", glpBase("org/Qwen4-8bit+glp", chat).?);
    try std.testing.expectEqualStrings("qwen4", glpBase("qwen4+glp:latest", "/api/chat").?);
    try std.testing.expect(glpBase("qwen4+glp:latest", chat) == null);
    try std.testing.expect(glpBase("qwen4", chat) == null);
    try std.testing.expect(glpBase("+glp", chat) == null);
}

test "glpOffered: an enabled vector on disk or the launch's offers +glp; a resident model the enabled vector it armed" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const reg = try ModelRegistry.init(a, io, null, 8, 0, null);
    defer reg.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "v.gguf", .data = "GGUF" });
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = rbuf[0..try tmp.dir.realPath(io, &rbuf)];
    const body = try std.fmt.allocPrint(a,
        \\{{"/m/on": {{"glp": {{"path": "{s}/v.gguf"}}}}, "/m/off": {{"glp": {{"path": "{s}/v.gguf", "enabled": false}}}},
        \\ "/m/gone": {{"glp": {{"path": "{s}/missing.gguf"}}}}}}
    , .{ root, root, root });
    defer a.free(body);
    var aliases: model_settings_mod.Cache = .{ .path = "", .settings = try model_settings_mod.parse(a, body) };
    defer aliases.deinit();
    const on = try reg.registerStub("on", "/m/on", 1);
    try std.testing.expect(glpOffered(io, &aliases, on));
    for ([_][]const u8{ "/m/off", "/m/gone", "/m/bare" }, [_][]const u8{ "off", "gone", "bare" }) |path, id| {
        try std.testing.expect(!glpOffered(io, &aliases, try reg.registerStub(id, path, 1)));
    }
    // Resident: only with the vector its load armed.
    on.state = .ready;
    try std.testing.expect(!glpOffered(io, &aliases, on));
    const layers = [_]u32{1};
    const directions = [_]f32{1};
    var v: glp.Vector = .{ .width = 1, .layers = &layers, .directions = &directions, .alpha_default = 1, .name = "t" };
    try std.testing.expect(glp.setSettings("/m/on", .{ .vector = &v, .alpha = 1 }));
    defer glp.setLaunch("", null);
    try std.testing.expect(glpOffered(io, &aliases, on));
    // What it armed still steers when the file is gone; switched off, the row goes.
    try tmp.dir.deleteFile(io, "v.gguf");
    try std.testing.expect(glpOffered(io, &aliases, on));
    const off = reg.peek("off").?;
    off.state = .ready;
    try std.testing.expect(glp.setSettings("/m/off", .{ .vector = &v, .alpha = 1 }));
    try std.testing.expect(!glpOffered(io, &aliases, off));
    // The launch's `--glp` offers it whatever the saved settings say.
    v.refs.store(2, .monotonic);
    glp.setLaunch("/m/bare", .{ .vector = &v, .alpha = 1 });
    try std.testing.expect(glpOffered(io, &aliases, reg.peek("bare").?));
}

test "resolveRequestModelId: a path names its own entry, never the default model" {
    const a = std.testing.allocator;
    const reg = try ModelRegistry.init(a, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();
    const good = try reg.registerStub("org/good", "/m/org/good", 1);
    reg.default_id = good.id;
    _ = try reg.registerStub("org/broken", "/m/org/broken", 1);
    var aliases: model_settings_mod.Cache = .{ .path = "" };
    defer aliases.deinit();

    try std.testing.expectEqualStrings("org/broken", resolveRequestModelId(reg, &aliases, "/m/org/broken", "/v1/chat/completions").id);
    try std.testing.expectEqualStrings("org/broken", resolveRequestModelId(reg, &aliases, "/m/org/broken/", "/v1/chat/completions").id);
    try std.testing.expectEqualStrings("org/broken", resolveRequestModelId(reg, &aliases, "org/broken", "/v1/chat/completions").id);
    try std.testing.expect(resolveRequestModelId(reg, &aliases, "/m/org/missing", "/v1/chat/completions") == .unknown_path);
    // Plain unknown names and the alias keep the default-model fallback.
    try std.testing.expect(resolveRequestModelId(reg, &aliases, "gpt-4", "/v1/chat/completions") == .unknown_name);
    try std.testing.expectEqualStrings("mlx-serve", resolveRequestModelId(reg, &aliases, "mlx-serve", "/v1/chat/completions").id);
    try std.testing.expectEqualStrings("", resolveRequestModelId(reg, &aliases, "", "/v1/chat/completions").id);
}

test "parseModelFromRequest reads the model out of a multipart form, not just JSON" {
    // `/v1/images/edits` is the ONE endpoint whose body is multipart, and model
    // resolution runs BEFORE the route translates that form to JSON. A JSON-only
    // scan finds no `"model":` key, so the request silently ran against the
    // DEFAULT model: live via Open WebUI an edit naming a Mage-Flow
    // model hit the default chat model and 400'd "Target model does not support
    // this media modality"; headless with no default it 503'd instead.
    const ct = "multipart/form-data; boundary=abc123";
    // aiohttp (Open WebUI's client) writes the scalar fields first, each with
    // its own Content-Type line, and the file part last.
    const body =
        "--abc123\r\nContent-Type: text/plain; charset=utf-8\r\n" ++
        "Content-Disposition: form-data; name=\"model\"\r\n\r\nddalcu/Mage-Flow-Edit-Turbo-MLX-Serve-8bit\r\n" ++
        "--abc123\r\nContent-Type: text/plain; charset=utf-8\r\n" ++
        "Content-Disposition: form-data; name=\"prompt\"\r\n\r\nmake it winter\r\n" ++
        "--abc123\r\nContent-Disposition: form-data; name=\"image\"; filename=\"i.png\"\r\n" ++
        "Content-Type: image/png\r\n\r\n\x89PNG\r\n\x1a\n\x00\r\n--abc123--\r\n";
    try std.testing.expectEqualStrings(
        "ddalcu/Mage-Flow-Edit-Turbo-MLX-Serve-8bit",
        parseModelFromRequest(body, ct) orelse "",
    );

    // A form with no `model` part is "use the default", same as JSON.
    const no_model = "--abc123\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhi\r\n--abc123--\r\n";
    try std.testing.expect(parseModelFromRequest(no_model, ct) == null);
    // An empty value is not an id either (aiohttp sends str(None) as "None",
    // but an unset field arrives empty).
    const empty = "--abc123\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n\r\n--abc123--\r\n";
    try std.testing.expect(parseModelFromRequest(empty, ct) == null);

    // JSON bodies are untouched — same answers as the JSON-only scanner, for
    // every other endpoint we serve.
    try std.testing.expectEqualStrings("m1", parseModelFromRequest("{\"model\":\"m1\"}", "application/json") orelse "");
    try std.testing.expectEqualStrings("m1", parseModelFromRequest("{\"model\":\"m1\"}", "") orelse "");
    try std.testing.expect(parseModelFromRequest("{\"prompt\":\"x\"}", "application/json") == null);
    // A multipart content-type with a JSON body (or a truncated form) degrades
    // to "no id" rather than misreading one.
    try std.testing.expect(parseModelFromRequest("{\"model\":\"m1\"}", ct) == null);
}

test "parseModelFromRequest: a form's JSON `request` part names the model; a `model` part wins wherever it sits" {
    // `/v1/systemone/image` carries the decision body as a part; dispatch must read the model there.
    const ct = "multipart/form-data; boundary=b";
    const request = "--b\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n{\"model\":\"jev-latest\",\"state\":\"s\"}\r\n";
    const image = "--b\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\nContent-Type: image/png\r\n\r\n\x89PNG\r\n";
    const model = "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm2\r\n";
    const end = "--b--\r\n";
    try testing.expectEqualStrings("jev-latest", parseModelFromRequest(image ++ request ++ end, ct).?);
    try testing.expectEqualStrings("m2", parseModelFromRequest(request ++ model ++ end, ct).?);
    try testing.expectEqualStrings("m2", parseModelFromRequest(model ++ request ++ end, ct).?);
    const no_model = "--b\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n{\"state\":\"s\"}\r\n";
    try testing.expect(parseModelFromRequest(no_model ++ image ++ end, ct) == null);
}

test "queryModel: GET /props?model=<id> routes to that model, percent-decoded" {
    var buf: [512]u8 = undefined;
    try testing.expectEqualStrings("mlx-community/Qwen3.5-0.8B", queryModel(&buf, "/props?x=1&model=mlx-community%2FQwen3.5-0.8B").?);
    try testing.expect(queryModel(&buf, "/props") == null);
    try testing.expect(queryModel(&buf, "/props?models=a") == null);
}
