//! OpenAI Responses API helpers.
//!
//! Pure data-handling for `POST /v1/responses` — input-item parsing, tool-shape
//! translation, output-item JSON builders, and the in-memory response store.
//! HTTP plumbing and generation orchestration live in `server.zig`.

const std = @import("std");
const chat_mod = @import("../../chat/chat.zig");
const appendJsonString = @import("../../../sdk/util/json_text.zig").appendJsonString;
const jsonEscape = @import("../format.zig").jsonEscape;
const request_text = @import("../request_text.zig");
const MediaBudget = @import("../../media/request_media.zig").MediaBudget;

// ─── small json helpers ──────────────────────────────────────────────────

pub fn serializeJsonValue(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), value: std.json.Value) !void {
    switch (value) {
        .null => try buf.appendSlice(allocator, "null"),
        .bool => |b| try buf.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var n: [24]u8 = undefined;
            const s = std.fmt.bufPrint(&n, "{d}", .{i}) catch "0";
            try buf.appendSlice(allocator, s);
        },
        .float => |f| {
            var n: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&n, "{d}", .{f}) catch
                std.fmt.bufPrint(&n, "{e}", .{f}) catch unreachable;
            try buf.appendSlice(allocator, s);
        },
        .string => |s| try appendJsonString(allocator, buf, s),
        .array => |arr| {
            try buf.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try buf.append(allocator, ',');
                try serializeJsonValue(allocator, buf, item);
            }
            try buf.append(allocator, ']');
        },
        .object => |obj| {
            try buf.append(allocator, '{');
            var iter = obj.iterator();
            var first = true;
            while (iter.next()) |entry| {
                if (!first) try buf.append(allocator, ',');
                first = false;
                try appendJsonString(allocator, buf, entry.key_ptr.*);
                try buf.append(allocator, ':');
                try serializeJsonValue(allocator, buf, entry.value_ptr.*);
            }
            try buf.append(allocator, '}');
        },
        .number_string => |s| try buf.appendSlice(allocator, s),
    }
}

// ─── ID generation ────────────────────────────────────────────────────────

/// Clients may bind permissions to a tool-call id (Claude Code requires at least 22 chars), so the
/// body is 144 bits from the system CSPRNG, never clock or counter that a caller can guess.
/// `randomSecure`, not `random`: `random` falls back to a weaker seed when entropy is unavailable.
pub fn makeId(io: std.Io, allocator: std.mem.Allocator, prefix: []const u8) ![]u8 {
    var raw: [18]u8 = undefined;
    try io.randomSecure(&raw);
    const enc = std.base64.url_safe_no_pad.Encoder;
    var body: [enc.calcSize(raw.len)]u8 = undefined;
    return std.fmt.allocPrint(allocator, "{s}_{s}", .{ prefix, enc.encode(&body, &raw) });
}

// ─── reasoning effort ────────────────────────────────────────────────────

pub const ReasoningConfig = struct {
    enable: bool,
    budget: i32,
    /// The client's raw `reasoning.effort` string, borrowed from the parsed
    /// request JSON — dsv4-family templates map it into the render
    /// (`chat.dsv4EffortFor`); null when the request didn't send one.
    effort: ?[]const u8 = null,
};

/// Map `reasoning.effort` → enable_thinking; the word keeps the default budget (it never caps thinking).
/// "none" is an explicit off, matching the chat and Anthropic surfaces;
/// `null` / non-object → thinking disabled, budget unchanged.
pub fn parseReasoning(reasoning_val: ?std.json.Value, default_budget: i32) ReasoningConfig {
    const v = reasoning_val orelse return .{ .enable = false, .budget = default_budget };
    if (v != .object) return .{ .enable = false, .budget = default_budget };
    const effort_val = v.object.get("effort") orelse return .{ .enable = true, .budget = default_budget };
    if (effort_val != .string) return .{ .enable = true, .budget = default_budget };
    const word = effort_val.string;
    if (std.mem.eql(u8, word, "none")) return .{ .enable = false, .budget = default_budget, .effort = word };
    return .{ .enable = true, .budget = default_budget, .effort = word };
}

// ─── text.format → schema constraint ──────────────────────────────────────

pub const TextFormat = struct {
    /// "text" | "json_object" | "json_schema"
    kind: []const u8,
    /// When kind == "json_schema": the schema value to enforce.
    schema_value: ?std.json.Value,
};

/// Decode the `text` field of a Responses request. Accepts both shapes:
///   • flat (current OpenAI Responses spec):
///       text.format = {type, name, schema, strict}
///   • nested (chat-completions-style, used by some clients/benches):
///       text.format = {type, json_schema: {name, schema, strict}}
/// Returns text-format ("text" by default) and the schema value to enforce.
pub fn parseTextFormat(text_val: ?std.json.Value) TextFormat {
    const v = text_val orelse return .{ .kind = "text", .schema_value = null };
    if (v != .object) return .{ .kind = "text", .schema_value = null };
    const fmt_val = v.object.get("format") orelse return .{ .kind = "text", .schema_value = null };
    if (fmt_val != .object) return .{ .kind = "text", .schema_value = null };
    const t_val = fmt_val.object.get("type") orelse return .{ .kind = "text", .schema_value = null };
    const t = if (t_val == .string) t_val.string else "text";
    // Prefer flat `schema`; fall back to nested `json_schema.schema`.
    var schema = fmt_val.object.get("schema");
    if (schema == null) {
        if (fmt_val.object.get("json_schema")) |js| if (js == .object) {
            schema = js.object.get("schema");
        };
    }
    return .{ .kind = t, .schema_value = schema };
}

/// Decode a chat-completions-style `response_format` field as an alternative to
/// `text.format` on /v1/responses. Some clients/benches send their /v1/chat/
/// completions adapter body to /v1/responses; accept it as an alias to avoid
/// silently dropping the schema constraint.
///   response_format = {type, json_schema: {name, schema, strict}}
///   response_format = {type, schema, name, strict}        (flat, also accepted)
pub fn parseResponseFormatAlias(rf_val: ?std.json.Value) TextFormat {
    const v = rf_val orelse return .{ .kind = "text", .schema_value = null };
    if (v != .object) return .{ .kind = "text", .schema_value = null };
    const t_val = v.object.get("type") orelse return .{ .kind = "text", .schema_value = null };
    const t = if (t_val == .string) t_val.string else "text";
    var schema = v.object.get("schema");
    if (schema == null) {
        if (v.object.get("json_schema")) |js| if (js == .object) {
            schema = js.object.get("schema");
        };
    }
    return .{ .kind = t, .schema_value = schema };
}

pub fn isToolOutput(t: []const u8) bool {
    return std.mem.eql(u8, t, "function_call_output") or std.mem.eql(u8, t, "custom_tool_call_output");
}

pub fn isCustomPatch(obj: std.json.ObjectMap) bool {
    const kind = obj.get("type") orelse return false;
    const name = obj.get("name") orelse return false;
    return kind == .string and std.mem.eql(u8, kind.string, "custom") and name == .string and std.mem.eql(u8, name.string, "apply_patch");
}

// ─── tools: Responses (flat) → OpenAI (nested) ───────────────────────────

/// The `(namespace, name)` pair a client resolves a namespaced call by;
/// both borrow from the parsed request (alive for the handler). The keys of
/// `aliases` are the names a model may spell the call with.
pub const NamespaceEntry = struct {
    namespace: []const u8,
    name: []const u8,
};

/// A group whose bare join was already held at declaration, so its declared
/// wire name took a `_N` suffix. `namespace`/`child` borrow the request and
/// `wire` borrows the alias-map key; nothing here is freed. Collisions are
/// rare, so this stays a small linear list rather than a hashed map.
const CollisionEntry = struct { namespace: []const u8, child: []const u8, wire: []const u8 };
const CollisionList = std.ArrayList(CollisionEntry);

/// `call_name -> (namespace, name)` plus the declaration-time collisions needed
/// to resolve a namespaced echo back to the name the current turn declared.
pub const NamespaceAliases = struct {
    aliases: std.StringHashMap(NamespaceEntry),
    collisions: CollisionList,
    custom_patch: bool = false,

    pub fn init(allocator: std.mem.Allocator) NamespaceAliases {
        return .{
            .aliases = std.StringHashMap(NamespaceEntry).init(allocator),
            .collisions = .empty,
        };
    }
};

/// Free the owned wire-name keys, then the map and the (borrowed) collisions.
pub fn freeNamespaceAliases(allocator: std.mem.Allocator, aliases: *NamespaceAliases) void {
    var it = aliases.aliases.iterator();
    while (it.next()) |e| allocator.free(e.key_ptr.*);
    aliases.aliases.deinit();
    aliases.collisions.deinit(allocator);
}

/// The wire name for (namespace, child): the measured Codex join, suffixed
/// `_N` if a flat tool (or an earlier member) already holds the name. Returns
/// the owned wire name, registers it in `taken`, and reports whether a suffix
/// was needed (so the caller can record the collision for echo resolution).
fn namespaceWireName(
    allocator: std.mem.Allocator,
    namespace: []const u8,
    child: []const u8,
    taken: *std.StringHashMap(void),
) !struct { wire: []u8, collided: bool } {
    const joined = try joinNsChild(allocator, namespace, child);
    defer allocator.free(joined);
    var wire = try allocator.dupe(u8, joined);
    errdefer allocator.free(wire);
    var collided = false;
    var suffix: usize = 2;
    while (taken.contains(wire)) {
        collided = true;
        // Allocate the next candidate BEFORE freeing the current one: a
        // failure here unwinds the still-owned `wire`, never a freed one.
        const next = try std.fmt.allocPrint(allocator, "{s}_{d}", .{ joined, suffix });
        allocator.free(wire);
        wire = next;
        suffix += 1;
    }
    _ = try taken.put(wire, {});
    return .{ .wire = wire, .collided = collided };
}

/// The measured Codex join rule: trailing `_` off the namespace, leading `_`
/// off the child, joined by `__`.
fn joinNsChild(allocator: std.mem.Allocator, namespace: []const u8, child: []const u8) ![]u8 {
    var ns = namespace;
    while (ns.len > 0 and ns[ns.len - 1] == '_') ns = ns[0 .. ns.len - 1];
    var ch = child;
    while (ch.len > 0 and ch[0] == '_') ch = ch[1..ch.len];
    return std.fmt.allocPrint(allocator, "{s}__{s}", .{ ns, ch });
}

/// Write one tool as the nested OpenAI form under `name` (which may differ from
/// the tool's own name when a namespace member is expanded to a wire name).
fn appendNestedFunctionTool(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    tool: std.json.ObjectMap,
    name: []const u8,
) !void {
    const desc = if (tool.get("description")) |v| (if (v == .string) v.string else "") else "";
    try buf.appendSlice(allocator, "{\"type\":\"function\",\"function\":{\"name\":");
    try appendJsonString(allocator, buf, name);
    try buf.appendSlice(allocator, ",\"description\":");
    try appendJsonString(allocator, buf, desc);
    try buf.appendSlice(allocator, ",\"parameters\":");
    if (isCustomPatch(tool)) {
        try buf.appendSlice(allocator,
            \\{"type":"object","properties":{"input":{"type":"string","description":"Raw apply_patch text from *** Begin Patch through *** End Patch, with real line breaks. No shell wrapper."}},"required":["input"],"additionalProperties":false}
        );
    } else if (tool.get("parameters")) |params_val| {
        try serializeJsonValue(allocator, buf, params_val);
    } else {
        try buf.appendSlice(allocator, "{}");
    }
    try buf.appendSlice(allocator, "}}");
}

/// Re-shape Responses tools (`{type:"function", name, parameters, description}`)
/// into the nested OpenAI form (`{type:"function", function:{name, parameters,
/// description}}`) that `chat_mod.formatChat` expects. Returns owned JSON.
///
/// A `namespace` tool is a container of ordinary client-executed function tools
/// (the shape Codex uses to wrap each MCP server), so its members are expanded
/// under a joined wire name instead of being skipped whole. When `aliases` is
/// given it is filled with `call_name -> (namespace, name)` so a resulting call
/// can be returned with its namespace intact. A model that drops the namespace
/// prefix (the history echoes the bare child name back at it) is answered too:
/// we register a unique bare child name as an alias next to its wire name.
pub fn buildToolsJson(
    allocator: std.mem.Allocator,
    tools_array: std.json.Array,
    aliases: ?*NamespaceAliases,
) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);

    // A null `aliases` still gets a map so every expanded wire name is owned and
    // freed exactly once here; `taken` borrows those keys, so they are freed only
    // after `taken` is deinited (defer LIFO).
    var owned_aliases = NamespaceAliases.init(allocator);
    const aliases_ref: *NamespaceAliases = if (aliases) |a| a else &owned_aliases;
    defer freeNamespaceAliases(allocator, &owned_aliases);

    // Flat function names are reserved first so an expanded member never
    // shadows a tool the client already resolves by its bare name.
    var taken = std.StringHashMap(void).init(allocator);
    defer taken.deinit();
    var child_counts = std.StringHashMap(u32).init(allocator);
    defer child_counts.deinit();
    var custom_patch = false;
    for (tools_array.items) |tool_val| {
        if (tool_val != .object) continue;
        const tool = tool_val.object;
        const t = if (tool.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
        if (std.mem.eql(u8, t, "namespace")) {
            const members = if (tool.get("tools")) |tv| (if (tv == .array) tv.array.items else null) else null;
            for (members orelse continue) |member_val| {
                if (member_val != .object) continue;
                const member = member_val.object;
                const mt = if (member.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (!std.mem.eql(u8, mt, "function")) continue;
                const child = if (member.get("name")) |v| (if (v == .string) v.string else "") else "";
                if (child.len == 0) continue;
                const n = child_counts.get(child) orelse 0;
                try child_counts.put(child, n + 1);
            }
            continue;
        }
        if (isCustomPatch(tool)) custom_patch = true;
        if (!std.mem.eql(u8, t, "function")) continue;
        if (tool.get("name")) |v| if (v == .string and v.string.len > 0) {
            _ = try taken.put(v.string, {});
        };
    }

    // A flat function of the same name keeps its original argument schema.
    aliases_ref.custom_patch = custom_patch and !taken.contains("apply_patch");
    if (aliases_ref.custom_patch) try taken.put("apply_patch", {});

    try buf.append(allocator, '[');
    var emitted: usize = 0;
    for (tools_array.items) |tool_val| {
        if (tool_val != .object) continue;
        const tool = tool_val.object;
        const t = if (tool.get("type")) |tv| (if (tv == .string) tv.string else "") else "";

        if (std.mem.eql(u8, t, "namespace")) {
            const ns_name = if (tool.get("name")) |v| (if (v == .string) v.string else "") else "";
            if (ns_name.len == 0) continue;
            const members = if (tool.get("tools")) |tv| (if (tv == .array) tv.array.items else null) else null;
            const members_items = members orelse continue;
            for (members_items) |member_val| {
                if (member_val != .object) continue;
                const member = member_val.object;
                const mt = if (member.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (!std.mem.eql(u8, mt, "function")) continue;
                const child = if (member.get("name")) |v| (if (v == .string) v.string else "") else "";
                if (child.len == 0) continue;
                const ns_wire = try namespaceWireName(allocator, ns_name, child, &taken);
                const wire = ns_wire.wire;
                // `wire` is in `taken` (borrowed) and handed to the alias map below,
                // which frees it after `taken` is gone; on a handoff error it is still
                // ours, so free it here. (Same shape as the `bare` registration.)
                var wire_owned = true;
                defer if (wire_owned) allocator.free(wire);
                if (emitted > 0) try buf.append(allocator, ',');
                emitted += 1;
                try appendNestedFunctionTool(allocator, &buf, member, wire);
                {
                    const al = aliases_ref;
                    // Put before any later fallible step; the map owns the key
                    // on success, so error paths free it (never a live key).
                    try al.aliases.put(wire, .{ .namespace = ns_name, .name = child });
                    wire_owned = false;
                    // Record a group whose bare join was already held so an
                    // echo of that join resolves to the declared name. Keep the
                    // first declaration; the wire name borrows the map key.
                    if (ns_wire.collided) {
                        var declared = false;
                        for (al.collisions.items) |c| {
                            if (std.mem.eql(u8, c.namespace, ns_name) and std.mem.eql(u8, c.child, child)) {
                                declared = true;
                                break;
                            }
                        }
                        if (!declared) try al.collisions.append(allocator, .{
                            .namespace = ns_name,
                            .child = child,
                            .wire = wire,
                        });
                    }
                    // A bare child name seen in one namespace only is how the
                    // model often spells the call; register it too. If a flat
                    // tool holds it already, or two namespaces share it, leave
                    // it to the flat/client resolution.
                    const unique = (child_counts.get(child) orelse 0) == 1;
                    if (unique and !taken.contains(child)) {
                        const bare = try allocator.dupe(u8, child);
                        var bare_owned = true;
                        defer if (bare_owned) allocator.free(bare);
                        try taken.put(bare, {});
                        try al.aliases.put(bare, .{ .namespace = ns_name, .name = child });
                        bare_owned = false;
                    }
                }
            }
            continue;
        }

        if (isCustomPatch(tool)) {
            if (!aliases_ref.custom_patch or !custom_patch) continue;
            custom_patch = false;
        } else if (!std.mem.eql(u8, t, "function")) continue;
        const name = if (tool.get("name")) |v| (if (v == .string) v.string else "") else "";

        if (emitted > 0) try buf.append(allocator, ',');
        emitted += 1;
        try appendNestedFunctionTool(allocator, &buf, tool, name);
    }
    try buf.append(allocator, ']');
    return try buf.toOwnedSlice(allocator);
}

/// Restore `(namespace, name)` for a call made by wire name or by a uniquely
/// registered bare child name. Flat tools and names the model invented return
/// `null` (emit a bare name, no namespace).
pub fn splitNamespaceToolName(aliases: ?*const NamespaceAliases, name: []const u8) ?NamespaceEntry {
    const al = aliases orelse return null;
    return al.aliases.get(name);
}

/// The name the current turn declared for (namespace, child), or null when the
/// group is not declared. Returns a slice borrowed from a live alias/collision
/// entry (alive for the handler): the bare join when it was free, else the `_N`
/// suffix recorded at declaration. One join is built only for the lookup.
fn declaredWireName(
    allocator: std.mem.Allocator,
    aliases: *const NamespaceAliases,
    namespace: []const u8,
    child: []const u8,
) ?[]const u8 {
    const joined = joinNsChild(allocator, namespace, child) catch return null;
    defer allocator.free(joined);
    if (aliases.aliases.get(joined)) |e| {
        if (std.mem.eql(u8, e.namespace, namespace) and std.mem.eql(u8, e.name, child))
            return aliases.aliases.getKeyPtr(joined).?.*;
    }
    for (aliases.collisions.items) |c| {
        if (std.mem.eql(u8, c.namespace, namespace) and std.mem.eql(u8, c.child, child))
            return c.wire;
    }
    return null;
}

// ─── output-item JSON builders ────────────────────────────────────────────

pub fn appendOutputTextMessage(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    item_id: []const u8,
    text: []const u8,
) !void {
    const esc_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    const esc_text = try jsonEscape(allocator, text);
    defer allocator.free(esc_text);
    try buf.appendSlice(allocator, "{\"type\":\"message\",\"id\":");
    try buf.appendSlice(allocator, esc_id);
    try buf.appendSlice(allocator, ",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":");
    try buf.appendSlice(allocator, esc_text);
    try buf.appendSlice(allocator, ",\"annotations\":[]}]}");
}

pub fn appendReasoningItem(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    item_id: []const u8,
    summary_text: []const u8,
) !void {
    const esc_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    const esc_text = try jsonEscape(allocator, summary_text);
    defer allocator.free(esc_text);
    try buf.appendSlice(allocator, "{\"type\":\"reasoning\",\"id\":");
    try buf.appendSlice(allocator, esc_id);
    try buf.appendSlice(allocator, ",\"summary\":[{\"type\":\"summary_text\",\"text\":");
    try buf.appendSlice(allocator, esc_text);
    try buf.appendSlice(allocator, "}]}");
}

pub const CallKind = enum {
    function_call,
    custom_tool_call,

    pub fn field(kind: CallKind) []const u8 {
        return if (kind == .custom_tool_call) "input" else "arguments";
    }
};

pub fn appendCallItem(
    kind: CallKind,
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    item_id: []const u8,
    call_id: []const u8,
    name: []const u8,
    arguments_json: []const u8,
    namespace: ?[]const u8,
) !void {
    const esc_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    const esc_call = try jsonEscape(allocator, call_id);
    defer allocator.free(esc_call);
    const esc_name = try jsonEscape(allocator, name);
    defer allocator.free(esc_name);
    const esc_args = try jsonEscape(allocator, arguments_json);
    defer allocator.free(esc_args);
    try buf.print(allocator, "{{\"type\":\"{s}\",\"id\":", .{@tagName(kind)});
    try buf.appendSlice(allocator, esc_id);
    try buf.appendSlice(allocator, ",\"call_id\":");
    try buf.appendSlice(allocator, esc_call);
    try buf.appendSlice(allocator, ",\"name\":");
    try buf.appendSlice(allocator, esc_name);
    if (namespace) |ns| {
        const esc_ns = try jsonEscape(allocator, ns);
        defer allocator.free(esc_ns);
        try buf.appendSlice(allocator, ",\"namespace\":");
        try buf.appendSlice(allocator, esc_ns);
    }
    try buf.print(allocator, ",\"{s}\":", .{kind.field()});
    try buf.appendSlice(allocator, esc_args);
    try buf.appendSlice(allocator, ",\"status\":\"completed\"}");
}

// ─── input-item parser ────────────────────────────────────────────────────

/// Owns parsed messages and their backing buffers. Free with `deinit`.
pub const ParsedInput = struct {
    messages: std.ArrayList(chat_mod.Message),
    /// Owned heap allocations backing message fields (tool_calls slices, image
    /// pixel bufs, concatenated content, etc.). Not arena-allocated because
    /// some pieces (image pixels) are freed by other paths.
    owned_strings: std.ArrayList([]const u8),
    owned_tool_calls: std.ArrayList([]chat_mod.ToolCall),
    owned_images: std.ArrayList([]chat_mod.ImageData),
    allocator: std.mem.Allocator,
    image_decode_failed: bool = false,
    media_budget: MediaBudget,
    has_current_tool_output: bool = false,
    /// The join of one item's text parts (`ChatConfig.partSeparator`).
    part_sep: []const u8,

    pub fn deinit(self: *ParsedInput) void {
        for (self.owned_strings.items) |s| self.allocator.free(s);
        for (self.owned_tool_calls.items) |tcs| self.allocator.free(tcs);
        for (self.owned_images.items) |imgs| {
            for (imgs) |img| self.allocator.free(img.pixels);
            self.allocator.free(imgs);
        }
        self.owned_strings.deinit(self.allocator);
        self.owned_tool_calls.deinit(self.allocator);
        self.owned_images.deinit(self.allocator);
        self.messages.deinit(self.allocator);
    }
};

/// Decode a single image_url string into preprocessed pixels. Provided as a
/// callback because the actual decoder lives in `server.zig` (uses stb_image
/// + the WebP decoder). Returns whether it appended anything; a false is recorded as
/// `image_decode_failed` so the surface can refuse the request by name.
/// Appends one entry per tower call an `image_url` expands into — usually one,
/// but LFM2-VL splits a large source into tiles plus a thumbnail. Appending
/// rather than returning is what lets a single URL produce several.
pub const ImageUrlDecoder = *const fn (
    allocator: std.mem.Allocator,
    list: *std.ArrayList(chat_mod.ImageData),
    url: []const u8,
    vp: chat_mod.VisionPreproc,
    budget: *MediaBudget,
) bool;

/// Translate a Responses `input` value (string or array of input items) into
/// `chat_mod.Message`s. Optionally prepends `instructions` as the single leading
/// `system` msg. Fresh instructions replace stored leading instructions;
/// historical late system notes remain in conversation order.
/// `previous_messages` are deep-referenced (not copied) into the result if
/// non-null — caller must keep them alive.
/// `namespace_aliases` (from `buildToolsJson`) rewrites echoed `function_call`
/// items — which carry the namespace Codex declared, not the wire name — so
/// the history shows the same name the current turn declares.
pub fn parseInput(
    allocator: std.mem.Allocator,
    input_val: std.json.Value,
    instructions: ?[]const u8,
    previous_messages: ?[]const chat_mod.Message,
    namespace_aliases: ?*const NamespaceAliases,
    image_decoder: ?ImageUrlDecoder,
    vp: chat_mod.VisionPreproc,
    part_sep: []const u8,
) !ParsedInput {
    var pi: ParsedInput = .{
        .part_sep = part_sep,
        .messages = std.ArrayList(chat_mod.Message).empty,
        .owned_strings = std.ArrayList([]const u8).empty,
        .owned_tool_calls = std.ArrayList([]chat_mod.ToolCall).empty,
        .owned_images = std.ArrayList([]chat_mod.ImageData).empty,
        .media_budget = .init(),
        .allocator = allocator,
    };
    errdefer pi.deinit();

    const fresh_instructions = if (instructions) |ins| (if (ins.len > 0) ins else null) else null;
    if (fresh_instructions) |ins| {
        try pi.messages.append(allocator, .{
            .role = "system",
            .content = ins,
        });
    }

    // Stored histories use the model-facing function name even for custom patches.
    var pending_patches = std.StringHashMap(void).init(allocator);
    defer pending_patches.deinit();
    if (previous_messages) |prev| {
        var leading = true;
        for (prev) |m| {
            const is_system = std.mem.eql(u8, m.role, "system");
            if (!is_system) leading = false;
            if (fresh_instructions != null and leading and is_system) continue;
            if (m.tool_calls) |calls| for (calls) |call| {
                if (std.mem.eql(u8, call.name, "apply_patch")) try pending_patches.put(call.id, {});
            };
            if (m.tool_call_id) |id| _ = pending_patches.remove(id);
            try pi.messages.append(allocator, m);
        }
    }

    switch (input_val) {
        .string => |s| {
            try pi.messages.append(allocator, .{ .role = "user", .content = s });
        },
        .array => |arr| {
            var turn: ?usize = null;
            for (arr.items) |item| {
                if (item != .object) {
                    turn = null;
                    continue;
                }
                const obj = item.object;
                const before = pi.messages.items.len;
                const t_val = obj.get("type") orelse {
                    // Bare {role, content} (some clients omit "type":"message")
                    try appendMessageItem(allocator, &pi, obj, image_decoder, vp);
                    try joinAssistantTurn(allocator, &pi, &turn, before);
                    continue;
                };
                if (t_val != .string) {
                    turn = null;
                    continue;
                }
                const t = t_val.string;
                const is_call = std.mem.eql(u8, t, "function_call") or std.mem.eql(u8, t, "custom_tool_call");
                // A dropped reasoning item leaves the turn open.
                if (!std.mem.eql(u8, t, "message") and !std.mem.eql(u8, t, "reasoning") and !is_call) turn = null;
                if (std.mem.eql(u8, t, "message")) {
                    try appendMessageItem(allocator, &pi, obj, image_decoder, vp);
                    try joinAssistantTurn(allocator, &pi, &turn, before);
                } else if (is_call) {
                    try appendFunctionCallInputItem(allocator, &pi, obj, namespace_aliases);
                    if (pi.messages.items.len > before and std.mem.eql(u8, t, "custom_tool_call")) {
                        try pending_patches.put(pi.messages.items[before].tool_calls.?[0].id, {});
                    }
                    try joinAssistantTurn(allocator, &pi, &turn, before);
                } else if (isToolOutput(t)) {
                    if (std.mem.eql(u8, t, "custom_tool_call_output")) {
                        const id = obj.get("call_id") orelse continue;
                        if (id != .string or !pending_patches.remove(id.string)) continue;
                    }
                    try appendFunctionCallOutputItem(allocator, &pi, obj, image_decoder, vp);
                    pi.has_current_tool_output = true;
                } else if (std.mem.eql(u8, t, "reasoning")) {
                    if (try appendReasoningInputItem(allocator, &pi, obj)) turn = pi.messages.items.len - 1;
                } else if (std.mem.eql(u8, t, "compaction")) {
                    appendCompactionInputItem(allocator, &pi, obj) catch {};
                } else {
                    // Unknown item type — skip silently.
                    continue;
                }
            }
        },
        else => {},
    }

    // Adjacent leading instructions share one turn; late notes stay in order
    // until the renderer checks the template's role support.
    if (try chat_mod.foldSystemMessages(allocator, &pi.messages, true)) |joined| {
        errdefer allocator.free(joined);
        try pi.owned_strings.append(allocator, joined);
    }

    return pi;
}

/// Appends the item's plaintext reasoning as an assistant turn. An item this server cannot read
/// (another provider's encrypted body, a malformed part) is dropped, as every reasoning item was
/// before replay: false = nothing appended.
fn appendReasoningInputItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    obj: std.json.ObjectMap,
) !bool {
    if (obj.get("encrypted_content")) |value| {
        if (value != .null) {
            if (value != .string) return false;
            // A readable summary cannot recover the omitted encrypted body.
            if (value.string.len > 0) return false;
        }
    }
    var text = std.ArrayList(u8).empty;
    defer text.deinit(allocator);
    // This server emits its full plaintext reasoning in summary_text. Prefer
    // explicit content when a caller supplies both content and a summary.
    const content: ?std.json.Value = if (obj.get("content")) |value|
        (if (value == .null) null else value)
    else
        null;
    const parts = content orelse obj.get("summary") orelse return false;
    if (parts != .array) return false;
    for (parts.array.items) |part| {
        if (part != .object) return false;
        const kind = part.object.get("type") orelse return false;
        const value = part.object.get("text") orelse return false;
        if (kind != .string or value != .string) return false;
        const valid = if (content != null)
            std.mem.eql(u8, kind.string, "reasoning_text") or std.mem.eql(u8, kind.string, "text")
        else
            std.mem.eql(u8, kind.string, "summary_text");
        if (!valid) return false;
        try text.appendSlice(allocator, value.string);
    }
    const owned = try text.toOwnedSlice(allocator);
    {
        errdefer allocator.free(owned);
        try pi.owned_strings.append(allocator, owned);
    }
    try pi.messages.append(allocator, .{
        .role = "assistant",
        .content = "",
        .reasoning_content = owned,
    });
    return true;
}

// One model turn arrives as separate items (reasoning, text, each call), so
// consecutive assistant items are one turn. Two nonempty texts stay two turns.
fn joinAssistantTurn(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    turn: *?usize,
    before: usize,
) !void {
    if (pi.messages.items.len != before + 1 or !std.mem.eql(u8, pi.messages.items[before].role, "assistant")) {
        turn.* = null;
        return;
    }
    const next = pi.messages.items[before];
    const index = turn.* orelse {
        turn.* = before;
        return;
    };
    const target = &pi.messages.items[index];
    if ((target.content.len > 0 and next.content.len > 0) or (target.images != null and next.images != null)) {
        turn.* = before;
        return;
    }
    if (next.tool_calls) |calls| {
        if (target.tool_calls) |existing| {
            const joined = try allocator.alloc(chat_mod.ToolCall, existing.len + calls.len);
            {
                errdefer allocator.free(joined);
                try pi.owned_tool_calls.append(allocator, joined);
            }
            @memcpy(joined[0..existing.len], existing);
            @memcpy(joined[existing.len..], calls);
            target.tool_calls = joined;
        } else {
            target.tool_calls = calls;
        }
    }
    if (next.content.len > 0) target.content = next.content;
    if (next.images) |images| target.images = images;
    pi.messages.items.len = before;
}

const text_kinds = [_][]const u8{ "input_text", "text", "output_text" };

/// Join the text parts (`input_text`/`text`/`output_text`) of a Responses
/// content array into `dest` in order, joined by `sep`; empty parts are
/// skipped, matching the `joinedTextParts` convention in server.zig.
fn appendTextParts(
    allocator: std.mem.Allocator,
    dest: *std.ArrayList(u8),
    parts: []const std.json.Value,
    sep: []const u8,
) !void {
    for (parts) |part| {
        const text = request_text.partText(part, &text_kinds) orelse continue;
        if (dest.items.len > 0) try dest.appendSlice(allocator, sep);
        try dest.appendSlice(allocator, text);
    }
}

/// Decode the `input_image` parts of a content array; the returned slice is owned by `pi`.
fn appendImageParts(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    parts: []const std.json.Value,
    image_decoder: ?ImageUrlDecoder,
    vp: chat_mod.VisionPreproc,
) !?[]chat_mod.ImageData {
    var image_list = std.ArrayList(chat_mod.ImageData).empty;
    errdefer {
        for (image_list.items) |img| allocator.free(img.pixels);
        image_list.deinit(allocator);
    }
    var lines: usize = 0;
    for (parts) |part| {
        lines += request_text.partLines(part, &text_kinds, pi.part_sep);
        if (part != .object) continue;
        const pt_val = part.object.get("type") orelse continue;
        if (pt_val != .string) continue;
        if (!std.mem.eql(u8, pt_val.string, "input_image")) continue;
        const url_val = part.object.get("image_url") orelse continue;
        const url = switch (url_val) {
            .string => |s| s,
            .object => |io| if (io.get("url")) |u| (if (u == .string) u.string else continue) else continue,
            else => continue,
        };
        const n = image_list.items.len;
        if (image_decoder) |dec| if (!dec(allocator, &image_list, url, vp, &pi.media_budget)) {
            pi.image_decode_failed = true;
        };
        for (image_list.items[n..]) |*img| img.text_lines = lines;
    }
    if (image_list.items.len == 0) {
        image_list.deinit(allocator);
        return null;
    }
    const owned = try image_list.toOwnedSlice(allocator);
    errdefer {
        for (owned) |img| allocator.free(img.pixels);
        allocator.free(owned);
    }
    try pi.owned_images.append(allocator, owned);
    return owned;
}

fn appendMessageItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    obj: std.json.ObjectMap,
    image_decoder: ?ImageUrlDecoder,
    vp: chat_mod.VisionPreproc,
) !void {
    const role_val = obj.get("role") orelse return;
    if (role_val != .string) return;
    const role = chat_mod.canonicalRole(role_val.string);

    const content_val = obj.get("content") orelse return;
    var content: []const u8 = "";
    var images: ?[]chat_mod.ImageData = null;

    switch (content_val) {
        .string => |s| content = s,
        .array => |arr| {
            var text_parts = std.ArrayList(u8).empty;
            defer text_parts.deinit(allocator);
            try appendTextParts(allocator, &text_parts, arr.items, pi.part_sep);
            if (text_parts.items.len > 0) {
                const owned = try allocator.dupe(u8, text_parts.items);
                try pi.owned_strings.append(allocator, owned);
                content = owned;
            }
            images = try appendImageParts(allocator, pi, arr.items, image_decoder, vp);
        },
        else => {},
    }

    if (content.len == 0 and images == null) return;
    try pi.messages.append(allocator, .{
        .role = role,
        .content = content,
        .images = if (images) |im| im else null,
    });
}

fn appendFunctionCallInputItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    obj: std.json.ObjectMap,
    namespace_aliases: ?*const NamespaceAliases,
) !void {
    const call_id = if (obj.get("call_id")) |v| (if (v == .string) v.string else "") else "";
    var name: []const u8 = if (obj.get("name")) |v| (if (v == .string) v.string else "") else "";
    const args = if (std.mem.eql(u8, obj.get("type").?.string, "custom_tool_call")) blk: {
        const input = obj.get("input") orelse return;
        if (call_id.len == 0 or input != .string or !std.mem.eql(u8, name, "apply_patch")) return;
        const owned = try std.json.Stringify.valueAlloc(allocator, .{ .input = input.string }, .{});
        errdefer allocator.free(owned);
        try pi.owned_strings.append(allocator, owned);
        break :blk owned;
    } else if (obj.get("arguments")) |v| (if (v == .string) v.string else "{}") else "{}";

    // A namespaced echo (`name`=child + `namespace`=declared namespace) is
    // rendered as the name the current turn declares. The declared name is
    // borrowed from a live alias entry, so it is not owned here.
    if (namespace_aliases) |al| {
        if (obj.get("namespace")) |nv| if (nv == .string and nv.string.len > 0 and name.len > 0) {
            if (declaredWireName(allocator, al, nv.string, name)) |declared| name = declared;
        };
    }

    const tcs = try allocator.alloc(chat_mod.ToolCall, 1);
    errdefer allocator.free(tcs);
    tcs[0] = .{ .id = call_id, .name = name, .arguments = args };
    try pi.owned_tool_calls.append(allocator, tcs);
    try pi.messages.append(allocator, .{
        .role = "assistant",
        .content = "",
        .tool_calls = tcs,
    });
}

fn appendFunctionCallOutputItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    obj: std.json.ObjectMap,
    image_decoder: ?ImageUrlDecoder,
    vp: chat_mod.VisionPreproc,
) !void {
    const call_id = if (obj.get("call_id")) |v| (if (v == .string) v.string else "") else "";
    const output_val = obj.get("output");
    var output: []const u8 = "";
    var images: ?[]chat_mod.ImageData = null;
    if (output_val) |v| {
        switch (v) {
            .string => |s| output = s,
            // Codex echoes `output` as an array of content parts; join its text
            // parts and decode its images the way message content is.
            .array => |arr| {
                var parts = std.ArrayList(u8).empty;
                defer parts.deinit(allocator);
                try appendTextParts(allocator, &parts, arr.items, pi.part_sep);
                if (parts.items.len > 0) {
                    const owned = try allocator.dupe(u8, parts.items);
                    try pi.owned_strings.append(allocator, owned);
                    output = owned;
                }
                images = try appendImageParts(allocator, pi, arr.items, image_decoder, vp);
            },
            else => {},
        }
    }
    try pi.messages.append(allocator, .{
        .role = "tool",
        .content = output,
        .tool_call_id = call_id,
        .images = images,
    });
}

// ─── compaction (round-trippable opaque blob) ────────────────────────────
//
// The OpenAI Responses spec treats `encrypted_content` as opaque, provider-
// defined data. We synthesize a self-describing blob: base64-encoded JSON of
// `{v:1, msgs:[{role, content}, ...]}`. No LLM call is required — the message
// list is a faithful (lossy on tool-calls / images) snapshot of the resolved
// input that round-trips back into a fresh response.create as `input`.

/// Encode a sequence of messages as a compaction blob (base64 over JSON).
/// Caller owns the returned slice. Tool calls / images are dropped — the blob
/// only carries text-form turns. That matches the spec's "summarized" framing
/// while staying self-contained.
pub fn encodeCompactionBlob(allocator: std.mem.Allocator, messages: []const chat_mod.Message) ![]u8 {
    var json_buf = std.ArrayList(u8).empty;
    defer json_buf.deinit(allocator);
    try json_buf.appendSlice(allocator, "{\"v\":1,\"msgs\":[");
    var emitted: usize = 0;
    for (messages) |m| {
        // Skip empty turns and tool-role messages (no faithful round-trip path).
        if (m.content.len == 0) continue;
        if (emitted > 0) try json_buf.append(allocator, ',');
        emitted += 1;
        const esc_role = try jsonEscape(allocator, m.role);
        defer allocator.free(esc_role);
        const esc_content = try jsonEscape(allocator, m.content);
        defer allocator.free(esc_content);
        try json_buf.appendSlice(allocator, "{\"role\":");
        try json_buf.appendSlice(allocator, esc_role);
        try json_buf.appendSlice(allocator, ",\"content\":");
        try json_buf.appendSlice(allocator, esc_content);
        try json_buf.append(allocator, '}');
    }
    try json_buf.appendSlice(allocator, "]}");

    const enc = std.base64.standard.Encoder;
    const out_len = enc.calcSize(json_buf.items.len);
    const out = try allocator.alloc(u8, out_len);
    _ = enc.encode(out, json_buf.items);
    return out;
}

fn appendCompactionInputItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    obj: std.json.ObjectMap,
) !void {
    const enc_val = obj.get("encrypted_content") orelse return;
    if (enc_val != .string) return;
    const enc_str = enc_val.string;
    if (enc_str.len == 0) return;

    const dec = std.base64.standard.Decoder;
    const dec_len = dec.calcSizeForSlice(enc_str) catch return;
    const decoded = try allocator.alloc(u8, dec_len);
    defer allocator.free(decoded);
    dec.decode(decoded, enc_str) catch return;

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, decoded, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const root = parsed.value.object;
    const v_val = root.get("v") orelse return;
    if (v_val != .integer or v_val.integer != 1) return;
    const msgs_val = root.get("msgs") orelse return;
    if (msgs_val != .array) return;

    for (msgs_val.array.items) |m_val| {
        if (m_val != .object) continue;
        const role_val = m_val.object.get("role") orelse continue;
        if (role_val != .string) continue;
        const content_val = m_val.object.get("content") orelse continue;
        if (content_val != .string) continue;

        // Inner JSON values are owned by `parsed` (freed at scope end).
        // Dupe both fields so they outlive this function.
        const role_owned = try allocator.dupe(u8, role_val.string);
        try pi.owned_strings.append(allocator, role_owned);
        const content_owned = try allocator.dupe(u8, content_val.string);
        try pi.owned_strings.append(allocator, content_owned);

        try pi.messages.append(allocator, .{
            .role = role_owned,
            .content = content_owned,
        });
    }
}

// ─── tool_choice → instruction string ────────────────────────────────────

pub const ToolChoice = struct {
    /// When false, tools are dropped from the request entirely.
    include_tools: bool,
    /// Owned by the caller (free with allocator) when non-null.
    instruction: ?[]const u8,
    /// A call the reply must make; a name borrows from the request JSON.
    forced: ?chat_mod.ForcedTool = null,
};

pub fn parseToolChoice(allocator: std.mem.Allocator, choice_val: ?std.json.Value, tools: ?std.json.Value) !ToolChoice {
    const v = choice_val orelse return .{ .include_tools = true, .instruction = null };
    switch (v) {
        .string => |s| {
            if (std.mem.eql(u8, s, "none")) return .{ .include_tools = false, .instruction = null };
            if (std.mem.eql(u8, s, "required")) {
                // A namespace is a container. The model must choose one of its expanded members.
                var forced = chat_mod.narrowForced(.any, tools);
                if (forced == .name) {
                    const tool = tools.?.array.items[0].object;
                    if (tool.get("type")) |kind| {
                        if (kind == .string and std.mem.eql(u8, kind.string, "namespace")) forced = .any;
                    }
                }
                return .{ .include_tools = true, .instruction = try chat_mod.toolChoiceInstruction(allocator, forced), .forced = forced };
            }
            return .{ .include_tools = true, .instruction = null }; // "auto" default
        },
        .object => |obj| {
            const t = if (obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
            if (!std.mem.eql(u8, t, "function") and !isCustomPatch(obj)) return .{ .include_tools = true, .instruction = null };
            const name = if (obj.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
            if (name.len == 0) return .{ .include_tools = true, .instruction = null };
            const forced: chat_mod.ForcedTool = .{ .name = name };
            return .{ .include_tools = true, .instruction = try chat_mod.toolChoiceInstruction(allocator, forced), .forced = forced };
        },
        else => return .{ .include_tools = true, .instruction = null },
    }
}

// ─── in-memory response store ────────────────────────────────────────────

pub const StoredResponse = struct {
    id: []u8,
    created_at: i64,
    model: []u8,
    status: []u8, // "completed" | "failed" | "incomplete"
    /// Pre-rendered final response JSON envelope (full body returned by
    /// `GET /v1/responses/{id}`). Owned by the arena.
    body_json: []u8,
    /// Snapshot of input + assistant messages used to produce this response.
    /// Used when a later request supplies `previous_response_id` — the saved
    /// messages are concatenated in front of the new input items. Owned by
    /// the arena (including all inner []const u8 slices and tool_calls).
    history: []chat_mod.Message,

    arena: std.heap.ArenaAllocator,

    list_node: std.DoublyLinkedList.Node = .{},
    /// One per holder: the store (or a WebSocket's cache) holds the first, and every
    /// `ResponseStore.get` adds one, so an eviction or DELETE never frees a history in use.
    refs: std.atomic.Value(u32) = .init(1),

    /// Drops one holder's reference; the last one frees the entry.
    pub fn release(self: *StoredResponse) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        var arena = self.arena;
        const gpa = arena.child_allocator;
        arena.deinit();
        gpa.destroy(self);
    }
};

pub const ResponseStore = struct {
    mu: std.Io.Mutex = .init,
    map: std.StringHashMapUnmanaged(*StoredResponse) = .{},
    lru: std.DoublyLinkedList = .{},
    cap: usize,
    gpa: std.mem.Allocator,
    io: std.Io,

    pub fn init(io: std.Io, gpa: std.mem.Allocator, cap: usize) ResponseStore {
        return .{ .io = io, .gpa = gpa, .cap = cap };
    }

    pub fn deinit(self: *ResponseStore) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var node = self.lru.first;
        while (node) |n| {
            const next = n.next;
            const sr: *StoredResponse = @fieldParentPtr("list_node", n);
            sr.release();
            node = next;
        }
        self.map.deinit(self.gpa);
        self.lru = .{};
    }

    /// Take ownership of `sr`. Evicts the LRU tail if at capacity.
    /// `sr.id` must already be set.
    pub fn put(self: *ResponseStore, sr: *StoredResponse) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        // If id already exists, evict the old entry first
        if (self.map.fetchRemove(sr.id)) |kv| {
            const old = kv.value;
            self.lru.remove(&old.list_node);
            old.release();
        }

        if (self.map.count() >= self.cap) {
            // Evict LRU tail
            if (self.lru.last) |tail_node| {
                const tail: *StoredResponse = @fieldParentPtr("list_node", tail_node);
                _ = self.map.remove(tail.id);
                self.lru.remove(tail_node);
                tail.release();
            }
        }

        try self.map.put(self.gpa, sr.id, sr);
        self.lru.prepend(&sr.list_node);
    }

    /// A new reference the caller `release`s. Touches LRU.
    pub fn get(self: *ResponseStore, id: []const u8) ?*StoredResponse {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const sr = self.map.get(id) orelse return null;
        _ = sr.refs.fetchAdd(1, .monotonic);
        self.lru.remove(&sr.list_node);
        self.lru.prepend(&sr.list_node);
        return sr;
    }

    /// Removes `id` and hands it to the caller, who owns it from here.
    pub fn take(self: *ResponseStore, id: []const u8) ?*StoredResponse {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const kv = self.map.fetchRemove(id) orelse return null;
        self.lru.remove(&kv.value.list_node);
        return kv.value;
    }

    /// Returns true if removed.
    pub fn delete(self: *ResponseStore, id: []const u8) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const kv = self.map.fetchRemove(id) orelse return false;
        self.lru.remove(&kv.value.list_node);
        kv.value.release();
        return true;
    }
};

// ─── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

test "parseReasoning maps effort levels" {
    // A word enables thinking at the default budget: it never caps thinking.
    const v_low = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"effort\":\"low\"}", .{});
    defer v_low.deinit();
    try testing.expectEqual(@as(i32, -1), parseReasoning(v_low.value, -1).budget);
    try testing.expectEqual(@as(i32, 300), parseReasoning(v_low.value, 300).budget);

    // high is uncapped: the default budget rides through.
    const v_high = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"effort\":\"high\"}", .{});
    defer v_high.deinit();
    try testing.expectEqual(@as(i32, -1), parseReasoning(v_high.value, -1).budget);

    try testing.expectEqual(false, parseReasoning(null, -1).enable);
    try testing.expectEqual(@as(i32, -1), parseReasoning(null, -1).budget);
}

// `none` is the OpenAI/gpt-5.1 spelling of an explicit thinking-off on the chat
// and Anthropic surfaces; Responses must agree, not treat a present effort as on.
test "parseReasoning: effort none is an explicit thinking-off" {
    const v = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"effort\":\"none\"}", .{});
    defer v.deinit();
    const cfg = parseReasoning(v.value, -1);
    try testing.expectEqual(false, cfg.enable);
    try testing.expectEqualStrings("none", cfg.effort.?);
}

test "parseTextFormat extracts schema from flat shape" {
    const json =
        \\{"format":{"type":"json_schema","name":"x","schema":{"type":"object"}}}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const tf = parseTextFormat(parsed.value);
    try testing.expectEqualStrings("json_schema", tf.kind);
    try testing.expect(tf.schema_value != null);
}

test "parseTextFormat default is text" {
    const tf = parseTextFormat(null);
    try testing.expectEqualStrings("text", tf.kind);
    try testing.expect(tf.schema_value == null);
}

test "parseTextFormat extracts schema from nested json_schema shape" {
    const json =
        \\{"format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"},"strict":true}}}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const tf = parseTextFormat(parsed.value);
    try testing.expectEqualStrings("json_schema", tf.kind);
    try testing.expect(tf.schema_value != null);
}

test "parseResponseFormatAlias accepts chat-style nested shape" {
    const json =
        \\{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"},"strict":true}}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const tf = parseResponseFormatAlias(parsed.value);
    try testing.expectEqualStrings("json_schema", tf.kind);
    try testing.expect(tf.schema_value != null);
}

test "parseResponseFormatAlias accepts flat shape too" {
    const json =
        \\{"type":"json_schema","name":"x","schema":{"type":"object"},"strict":true}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const tf = parseResponseFormatAlias(parsed.value);
    try testing.expectEqualStrings("json_schema", tf.kind);
    try testing.expect(tf.schema_value != null);
}

test "parseResponseFormatAlias default is text" {
    const tf = parseResponseFormatAlias(null);
    try testing.expectEqualStrings("text", tf.kind);
    try testing.expect(tf.schema_value == null);
}

test "parseInput detects current tool result items" {
    const json =
        \\[
        \\  {"type":"message","role":"user","content":"hi"},
        \\  {"type":"function_call_output","call_id":"call_1","output":"{}"}
        \\]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    var first = try parseInput(testing.allocator, parsed.value, null, null, null, null, .{}, "\n");
    defer first.deinit();
    try testing.expect(first.has_current_tool_output);
    var next = try parseInput(testing.allocator, .{ .string = "hi" }, null, first.messages.items, null, null, .{}, "\n");
    defer next.deinit();
    try testing.expect(!next.has_current_tool_output);
}

test "serializeJsonValue writes nested keys and strings without scratch allocations" {
    const json =
        \\{"a\"b":["x\\y",{"line\nbreak":"\u0008\u000c\u001b café"}]}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();

    var storage: [json.len]u8 = undefined;
    var buf = std.ArrayList(u8).initBuffer(&storage);
    try serializeJsonValue(testing.failing_allocator, &buf, parsed.value);
    try testing.expectEqualStrings(json, buf.items);
}

test "serializeJsonValue preserves tool schema bounds outside the decimal buffer" {
    const schema = try std.json.parseFromSlice(std.json.Value, testing.allocator,
        \\{"minimum":1e-40,"maximum":1e40}
    , .{});
    defer schema.deinit();

    var storage: [128]u8 = undefined;
    var buf = std.ArrayList(u8).initBuffer(&storage);
    try serializeJsonValue(testing.failing_allocator, &buf, schema.value);
    const Bounds = struct { minimum: f64, maximum: f64 };
    const parsed = try std.json.parseFromSlice(Bounds, testing.allocator, buf.items, .{});
    defer parsed.deinit();
    try testing.expectEqual(@as(f64, 1e-40), parsed.value.minimum);
    try testing.expectEqual(@as(f64, 1e40), parsed.value.maximum);
}

test "appendNestedFunctionTool escapes the name and description in the output buffer" {
    const tool = try std.json.parseFromSlice(std.json.Value, testing.allocator,
        \\{"description":"use \"x\"\n","parameters":{"required":["x"]}}
    , .{});
    defer tool.deinit();
    const want =
        \\{"type":"function","function":{"name":"a\\b","description":"use \"x\"\n","parameters":{"required":["x"]}}}
    ;
    var storage: [want.len]u8 = undefined;
    var buf = std.ArrayList(u8).initBuffer(&storage);
    try appendNestedFunctionTool(testing.failing_allocator, &buf, tool.value.object, "a\\b");
    try testing.expectEqualStrings(want, buf.items);
}

test "buildToolsJson nests Responses-shape into OpenAI-shape" {
    const json =
        \\[{"type":"function","name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const out = try buildToolsJson(testing.allocator, parsed.value.array, null);
    defer testing.allocator.free(out);
    try testing.expect(std.mem.indexOf(u8, out, "\"function\":{\"name\":\"get_weather\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"parameters\":{") != null);
    // Make sure top-level "type" wraps it
    try testing.expect(std.mem.startsWith(u8, out, "[{\"type\":\"function\""));
}

test "buildToolsJson skips non-function tools" {
    const json =
        \\[{"type":"web_search"},{"type":"function","name":"f","parameters":{}}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const out = try buildToolsJson(testing.allocator, parsed.value.array, null);
    defer testing.allocator.free(out);
    // Only the function tool should be emitted, no leading comma
    try testing.expect(std.mem.startsWith(u8, out, "[{"));
    try testing.expect(std.mem.indexOf(u8, out, "web_search") == null);
}

test "buildToolsJson expands namespace groups under wire names" {
    const json =
        \\[{"type":"namespace","name":"mcp__demo__","description":"Demo","tools":[{"type":"function","name":"get_weather","description":"W","parameters":{"type":"object","required":["city"]}},{"type":"function","name":"get_time"}]}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    var aliases = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases);
    const out = try buildToolsJson(testing.allocator, parsed.value.array, &aliases);
    defer testing.allocator.free(out);
    try testing.expect(std.mem.indexOf(u8, out, "\"function\":{\"name\":\"mcp__demo__get_weather\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"function\":{\"name\":\"mcp__demo__get_time\"") != null);
    // Wire name joins namespace + child (the measured Codex join); the
    // returned namespace keeps the client's original spelling, trailing '_'
    // included.
    try testing.expectEqualStrings("mcp__demo__", splitNamespaceToolName(&aliases, "mcp__demo__get_weather").?.namespace);
    try testing.expectEqualStrings("get_weather", splitNamespaceToolName(&aliases, "mcp__demo__get_weather").?.name);
}

test "buildToolsJson wire name survives a flat collision" {
    const json =
        \\[{"type":"function","name":"mcp__demo__get_weather"},{"type":"namespace","name":"mcp__demo__","tools":[{"type":"function","name":"get_weather"}]}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    var aliases = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases);
    const out = try buildToolsJson(testing.allocator, parsed.value.array, &aliases);
    defer testing.allocator.free(out);
    try testing.expect(std.mem.indexOf(u8, out, "\"name\":\"mcp__demo__get_weather_2\"") != null);
    try testing.expect(splitNamespaceToolName(&aliases, "mcp__demo__get_weather") == null);
    try testing.expectEqualStrings("get_weather", splitNamespaceToolName(&aliases, "mcp__demo__get_weather_2").?.name);
}

test "splitNamespaceToolName passes flat and invented names through" {
    try testing.expect(splitNamespaceToolName(null, "get_weather") == null);
    var aliases = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases);
    try testing.expect(splitNamespaceToolName(&aliases, "get_weather") == null);
}

test "buildToolsJson registers a unique bare child name as alias" {
    const json =
        \\[{"type":"namespace","name":"mcp__demo__","tools":[{"type":"function","name":"search"}]}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    var aliases = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases);
    const out = try buildToolsJson(testing.allocator, parsed.value.array, &aliases);
    defer testing.allocator.free(out);
    // The model often drops the namespace prefix; the bare call still returns namespaced.
    const e = splitNamespaceToolName(&aliases, "search").?;
    try testing.expectEqualStrings("mcp__demo__", e.namespace);
    try testing.expectEqualStrings("search", e.name);
}

test "buildToolsJson skips the bare alias on ambiguity or flat collision" {
    const ambiguous =
        \\[{"type":"namespace","name":"a","tools":[{"type":"function","name":"go"}]},{"type":"namespace","name":"b","tools":[{"type":"function","name":"go"}]}]
    ;
    const parsed_a = try std.json.parseFromSlice(std.json.Value, testing.allocator, ambiguous, .{});
    defer parsed_a.deinit();
    var aliases_a = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases_a);
    const out_a = try buildToolsJson(testing.allocator, parsed_a.value.array, &aliases_a);
    defer testing.allocator.free(out_a);
    try testing.expect(splitNamespaceToolName(&aliases_a, "go") == null);
    try testing.expect(splitNamespaceToolName(&aliases_a, "a__go") != null);
    try testing.expect(splitNamespaceToolName(&aliases_a, "b__go") != null);

    const colliding =
        \\[{"type":"function","name":"go"},{"type":"namespace","name":"ns","tools":[{"type":"function","name":"go"}]}]
    ;
    const parsed_c = try std.json.parseFromSlice(std.json.Value, testing.allocator, colliding, .{});
    defer parsed_c.deinit();
    var aliases_c = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases_c);
    const out_c = try buildToolsJson(testing.allocator, parsed_c.value.array, &aliases_c);
    defer testing.allocator.free(out_c);
    // The flat tool owns the bare name; only the wire form is namespaced.
    try testing.expect(splitNamespaceToolName(&aliases_c, "go") == null);
    try testing.expect(splitNamespaceToolName(&aliases_c, "ns__go") != null);
}

// Fixed-pool, LIFO free-list allocator: a freed <=64B slot is reused by the next
// same-size alloc. SafeAllocator never reuses a just-freed slot, so only this
// reproduces the `taken` use-after-free.
const SlotAllocator = struct {
    const Self = @This();
    const SLOT = 64;
    const NSLOT = 1024;
    const NFREE = 1024;
    pool: [SLOT * NSLOT]u8,
    bump: usize,
    free_stack: [NFREE]usize,
    free_top: usize,
    const Allocator = std.mem.Allocator;
    const Alignment = std.mem.Alignment;
    fn init() Self {
        return .{ .pool = undefined, .bump = 0, .free_stack = undefined, .free_top = 0 };
    }
    fn selfOf(ctx: *anyopaque) *Self {
        return @ptrCast(@alignCast(ctx));
    }
    fn basePtr(self: *Self) [*]u8 {
        return @ptrCast(&self.pool[0]);
    }
    fn rawAlloc(ctx: *anyopaque, len: usize, alignment: Alignment, ra: usize) ?[*]u8 {
        const self = selfOf(ctx);
        if (len <= SLOT and alignment.toByteUnits() <= SLOT) {
            if (self.free_top > 0) {
                self.free_top -= 1;
                return self.basePtr() + (self.free_stack[self.free_top] * SLOT);
            }
            if (self.bump + SLOT > self.pool.len) return null;
            const idx = self.bump / SLOT;
            self.bump += SLOT;
            return self.basePtr() + (idx * SLOT);
        }
        return std.heap.page_allocator.rawAlloc(len, alignment, ra);
    }
    fn rawFree(ctx: *anyopaque, memory: []u8, alignment: Alignment, ra: usize) void {
        const self = selfOf(ctx);
        const b = @intFromPtr(self.basePtr());
        const p = @intFromPtr(memory.ptr);
        if (p >= b and (p - b) < self.pool.len) {
            self.free_stack[self.free_top] = (p - b) / SLOT;
            self.free_top += 1;
        } else {
            std.heap.page_allocator.rawFree(memory, alignment, ra);
        }
    }
    fn rawResize(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ra: usize) bool {
        _ = ctx;
        _ = memory;
        _ = alignment;
        _ = new_len;
        _ = ra;
        return false;
    }
    fn rawRemap(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ra: usize) ?[*]u8 {
        _ = ctx;
        _ = memory;
        _ = alignment;
        _ = new_len;
        _ = ra;
        return null;
    }
    const VTable = Allocator.VTable;
    const vtable = VTable{ .alloc = rawAlloc, .resize = rawResize, .remap = rawRemap, .free = rawFree };
    fn allocator(self: *Self) Allocator {
        return Allocator{ .ptr = self, .vtable = &vtable };
    }
};

test "buildToolsJson namespaced output is independent of the aliases map" {
    // The two children's joined names share a length and a Wyhash fingerprint, so
    // a dangling `taken` key (freed wire, slot reused) reads the second as a false
    // collision and suffixes it. Bar: both emit unsuffixed, the `_2` form absent.
    var slot_alloc: SlotAllocator = .init();
    const alloc = slot_alloc.allocator();
    const json =
        \\[{"type":"namespace","name":"mcp__demo__","tools":[{"type":"function","name":"00000000","parameters":{}},{"type":"function","name":"00000623","parameters":{}}]}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();

    const out_null = try buildToolsJson(alloc, parsed.value.array, null);
    defer alloc.free(out_null);

    try testing.expect(std.mem.indexOf(u8, out_null, "\"name\":\"mcp__demo__00000000\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_null, "\"name\":\"mcp__demo__00000623\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_null, "mcp__demo__00000623_2") == null);
}

test "parseInput rewrites a namespaced function_call echo to its declared wire name" {
    const tools =
        \\[{"type":"namespace","name":"mcp__demo__","description":"D","tools":[{"type":"function","name":"get_weather","parameters":{}},{"type":"function","name":"get_time"}]}]
    ;
    const tp = try std.json.parseFromSlice(std.json.Value, testing.allocator, tools, .{});
    defer tp.deinit();
    var aliases = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases);
    const out = try buildToolsJson(testing.allocator, tp.value.array, &aliases);
    defer testing.allocator.free(out);

    const input =
        \\[
        \\  {"type":"function_call","call_id":"call_1","name":"get_weather","namespace":"mcp__demo__","arguments":"{\"city\":\"sf\"}"},
        \\  {"type":"function_call_output","call_id":"call_1","output":"sunny"}
        \\]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, input, .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, null, null, &aliases, null, .{}, "\n");
    defer pi.deinit();
    // History must echo the name the model was shown this turn (the wire name),
    // so the next call spells the declared name — not the bare child name.
    try testing.expectEqualStrings("mcp__demo__get_weather", pi.messages.items[0].tool_calls.?[0].name);
}

test "parseInput rewrites a colliding echo to its suffixed declared name" {
    const tools =
        \\[{"type":"function","name":"mcp__demo__get_weather","parameters":{}},{"type":"namespace","name":"mcp__demo__","tools":[{"type":"function","name":"get_weather","parameters":{}}]}]
    ;
    const tp = try std.json.parseFromSlice(std.json.Value, testing.allocator, tools, .{});
    defer tp.deinit();
    var aliases = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases);
    const out = try buildToolsJson(testing.allocator, tp.value.array, &aliases);
    defer testing.allocator.free(out);

    const input =
        \\[{"type":"function_call","call_id":"call_1","name":"get_weather","namespace":"mcp__demo__","arguments":"{}"}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, input, .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, null, null, &aliases, null, .{}, "\n");
    defer pi.deinit();
    // The bare join belongs to the FLAT tool; the member's declared name is
    // the suffixed one, so the echo must carry `..._2`.
    try testing.expectEqualStrings("mcp__demo__get_weather_2", pi.messages.items[0].tool_calls.?[0].name);
}

test "parseInput resolves an echo declared past a multi-suffix collision" {
    const tools =
        \\[{"type":"function","name":"mcp__demo__get_weather","parameters":{}},{"type":"function","name":"mcp__demo__get_weather_2","parameters":{}},{"type":"namespace","name":"mcp__demo__","tools":[{"type":"function","name":"get_weather","parameters":{}}]}]
    ;
    const tp = try std.json.parseFromSlice(std.json.Value, testing.allocator, tools, .{});
    defer tp.deinit();
    var aliases = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases);
    const out = try buildToolsJson(testing.allocator, tp.value.array, &aliases);
    defer testing.allocator.free(out);

    const input =
        \\[{"type":"function_call","call_id":"call_1","name":"get_weather","namespace":"mcp__demo__","arguments":"{}"}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, input, .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, null, null, &aliases, null, .{}, "\n");
    defer pi.deinit();
    // Flat holds base and _2, so the member's declared name is the _3 suffix;
    // the echo must resolve to it, not stop at the absent _2.
    try testing.expect(std.mem.indexOf(u8, out, "\"name\":\"mcp__demo__get_weather_3\"") != null);
    try testing.expectEqualStrings("mcp__demo__get_weather_3", pi.messages.items[0].tool_calls.?[0].name);
}

test "parseInput resolves echoes of two groups that share one join" {
    const tools =
        \\[{"type":"namespace","name":"a__b","tools":[{"type":"function","name":"c","parameters":{}}]},{"type":"namespace","name":"a","tools":[{"type":"function","name":"b__c","parameters":{}}]}]
    ;
    const tp = try std.json.parseFromSlice(std.json.Value, testing.allocator, tools, .{});
    defer tp.deinit();
    var aliases = NamespaceAliases.init(testing.allocator);
    defer freeNamespaceAliases(testing.allocator, &aliases);
    const out = try buildToolsJson(testing.allocator, tp.value.array, &aliases);
    defer testing.allocator.free(out);

    // (a__b,c) keeps the bare join; (a,b__c) collides onto it and is suffixed.
    try testing.expect(std.mem.indexOf(u8, out, "\"name\":\"a__b__c\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"name\":\"a__b__c_2\"") != null);

    const input =
        \\[{"type":"function_call","call_id":"call_1","name":"c","namespace":"a__b","arguments":"{}"},{"type":"function_call","call_id":"call_2","name":"b__c","namespace":"a","arguments":"{}"}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, input, .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, null, null, &aliases, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqualStrings("a__b__c", pi.messages.items[0].tool_calls.?[0].name);
    try testing.expectEqualStrings("a__b__c_2", pi.messages.items[0].tool_calls.?[1].name);
}

test "buildToolsJson with null aliases still emits wire names and leaks nothing" {
    const json =
        \\[{"type":"namespace","name":"mcp__demo__","tools":[{"type":"function","name":"get_weather"},{"type":"function","name":"get_time"}]},{"type":"function","name":"mcp__demo__get_time"}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    // std.testing.allocator fails the test on any wire name not freed here.
    const out = try buildToolsJson(testing.allocator, parsed.value.array, null);
    defer testing.allocator.free(out);
    try testing.expect(std.mem.indexOf(u8, out, "\"name\":\"mcp__demo__get_weather\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"name\":\"mcp__demo__get_time_2\"") != null);
}

test "appendFunctionCallItem serializes namespace only when set" {
    var set_buf = std.ArrayList(u8).empty;
    defer set_buf.deinit(testing.allocator);
    try appendCallItem(.function_call, testing.allocator, &set_buf, "fc_1", "call_1", "get_weather", "{}", "mcp__demo__");
    try testing.expect(std.mem.indexOf(u8, set_buf.items, "\"name\":\"get_weather\",\"namespace\":\"mcp__demo__\"") != null);

    var flat_buf = std.ArrayList(u8).empty;
    defer flat_buf.deinit(testing.allocator);
    try appendCallItem(.function_call, testing.allocator, &flat_buf, "fc_2", "call_2", "get_weather", "{}", null);
    try testing.expect(std.mem.indexOf(u8, flat_buf.items, "namespace") == null);
}

test "parseInput string becomes single user message" {
    const v: std.json.Value = .{ .string = "hello" };
    var pi = try parseInput(testing.allocator, v, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 1), pi.messages.items.len);
    try testing.expectEqualStrings("user", pi.messages.items[0].role);
    try testing.expectEqualStrings("hello", pi.messages.items[0].content);
}

test "parseInput reads a developer item as the system turn" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator,
        \\[{"role":"developer","content":"You are S."},{"role":"user","content":"hi"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
    try testing.expectEqualStrings("system", pi.messages.items[0].role);
    try testing.expectEqualStrings("You are S.", pi.messages.items[0].content);
}

fn testRejectingDecoder(_: std.mem.Allocator, _: *std.ArrayList(chat_mod.ImageData), _: []const u8, _: chat_mod.VisionPreproc, _: *MediaBudget) bool {
    return false;
}

fn testAcceptingDecoder(allocator: std.mem.Allocator, list: *std.ArrayList(chat_mod.ImageData), _: []const u8, _: chat_mod.VisionPreproc, _: *MediaBudget) bool {
    const px = allocator.alloc(u8, 4) catch return false;
    list.append(allocator, .{ .pixels = px, .width = 1, .height = 1 }) catch {
        allocator.free(px);
        return false;
    };
    return true;
}

test "parseInput keeps a function_call_output input_image" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text","text":"Read image file [image/png]"},{"type":"input_image","image_url":"data:image/png;base64,AAAA"}]}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, null, null, null, testAcceptingDecoder, .{}, "\n");
    defer pi.deinit();
    try std.testing.expect(!pi.image_decode_failed);
    try std.testing.expectEqual(@as(usize, 1), pi.messages.items.len);
    const m = pi.messages.items[0];
    try std.testing.expectEqualStrings("tool", m.role);
    try std.testing.expectEqualStrings("call_1", m.tool_call_id.?);
    try std.testing.expectEqualStrings("Read image file [image/png]", m.content);
    try std.testing.expect(m.images != null);
    try std.testing.expectEqual(@as(usize, 1), m.images.?.len);
}

test "parseInput keeps a user message input_image" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":[{"type":"input_text","text":"what is this"},{"type":"input_image","image_url":"data:image/png;base64,AAAA"}]}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, null, null, null, testAcceptingDecoder, .{}, "\n");
    defer pi.deinit();
    try std.testing.expect(!pi.image_decode_failed);
    try std.testing.expectEqual(@as(usize, 1), pi.messages.items.len);
    try std.testing.expectEqualStrings("user", pi.messages.items[0].role);
    try std.testing.expectEqualStrings("what is this", pi.messages.items[0].content);
    try std.testing.expectEqual(@as(usize, 1), pi.messages.items[0].images.?.len);
}

test "parseInput: an image keeps its place between the text parts, as DeepSeek's encoder renders it" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":[{"type":"input_text","text":"Before:"},{"type":"input_image","image_url":"data:,"},{"type":"input_image","file_id":"skipped"},{"type":"input_text","text":"After:\ncropped"},{"type":"input_image","image_url":"data:,"},{"type":"input_image","image_url":"data:,"},{"type":"input_text","text":"What changed?"}]},
        \\ {"type":"function_call_output","call_id":"call_1","output":[{"type":"input_image","image_url":"data:,"},{"type":"input_text","text":"page 1"},{"type":"input_image","image_url":"data:,"}]}]
    , .{});
    defer parsed.deinit();
    const cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = allocator, .image_placeholder = "<｜deepseek_image｜>" };
    var pi = try parseInput(allocator, parsed.value, null, null, null, testAcceptingDecoder, .{}, cfg.partSeparator());
    defer pi.deinit();
    const json = try chat_mod.serializeMessagesJsonFor(allocator, pi.messages.items, .null_literal, &cfg);
    defer allocator.free(json);
    const out = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer out.deinit();
    const msgs = out.value.array.items;
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    try std.testing.expectEqualStrings("<｜deepseek_image｜>\n\npage 1\n\n<｜deepseek_image｜>", msgs[1].object.get("content").?.string);
    // The same parts through the release's encoding.py (tests/dsv41_template_ab.py).
    const cases = try std.json.parseFromSlice(std.json.Value, allocator, @embedFile("../../../fixtures/dsv41_template_cases.json"), .{});
    defer cases.deinit();
    const prompt = try std.mem.concat(allocator, u8, &.{ "<｜begin▁of▁sentence｜><｜User｜>", msgs[0].object.get("content").?.string, "<｜Assistant｜></think>" });
    defer allocator.free(prompt);
    for (cases.value.array.items) |c| {
        if (std.mem.eql(u8, c.object.get("label").?.string, "images between text/chat"))
            return std.testing.expectEqualStrings(c.object.get("expected").?.string, prompt);
    }
    return error.CaseMissing;
}

test "parseInput: DeepSeek-V4.1 joins a message's parts with blank lines, as its encoder does" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":[{"type":"input_text","text":"first"},{"type":"input_text","text":"second\n"},{"type":"input_image","image_url":"data:,"},{"type":"input_text","text":"third"}]}]
    , .{});
    defer parsed.deinit();
    const cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = allocator, .image_placeholder = "<IMG>" };
    var pi = try parseInput(allocator, parsed.value, null, null, null, testAcceptingDecoder, .{}, cfg.partSeparator());
    defer pi.deinit();
    const json = try chat_mod.serializeMessagesJsonFor(allocator, pi.messages.items, .null_literal, &cfg);
    defer allocator.free(json);
    try std.testing.expectEqualStrings("[{\"role\":\"user\",\"content\":\"first\\n\\nsecond\\n\\n\\n<IMG>\\n\\nthird\"}]", json);
}

test "parseInput records a function_call_output image the decoder could not read" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_image","image_url":"http://example.invalid/x.png"}]}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, null, null, null, testRejectingDecoder, .{}, "\n");
    defer pi.deinit();
    try std.testing.expect(pi.image_decode_failed);
    try std.testing.expectEqual(@as(usize, 1), pi.messages.items.len);
}

test "parseInput records an input_image the decoder could not read" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":[{"type":"input_text","text":"what is this"},{"type":"input_image","image_url":"http://example.invalid/x.png"}]}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, null, null, null, testRejectingDecoder, .{}, "\n");
    defer pi.deinit();
    try std.testing.expect(pi.image_decode_failed);
    try std.testing.expectEqual(@as(usize, 1), pi.messages.items.len);
}

test "parseInput with instructions prepends system" {
    const v: std.json.Value = .{ .string = "hi" };
    var pi = try parseInput(testing.allocator, v, "You are a pirate", null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
    try testing.expectEqualStrings("system", pi.messages.items[0].role);
    try testing.expectEqualStrings("user", pi.messages.items[1].role);
}

test "mid-system: fresh Responses instructions retain historical late notes" {
    const prev = [_]chat_mod.Message{
        .{ .role = "system", .content = "old instructions" },
        .{ .role = "user", .content = "first" },
        .{ .role = "system", .content = "historical note" },
        .{ .role = "assistant", .content = "answer" },
    };
    var pi = try parseInput(testing.allocator, .{ .string = "next" }, "new instructions", &prev, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 5), pi.messages.items.len);
    try testing.expectEqualStrings("new instructions", pi.messages.items[0].content);
    try testing.expectEqualStrings("historical note", pi.messages.items[2].content);
}

test "parseInput replaces stored system when fresh instructions are provided" {
    const v: std.json.Value = .{ .string = "next" };
    const prev = [_]chat_mod.Message{
        .{ .role = "system", .content = "old instructions" },
        .{ .role = "user", .content = "first" },
        .{ .role = "assistant", .content = "answer" },
    };
    var pi = try parseInput(testing.allocator, v, "new instructions", &prev, null, null, .{}, "\n");
    defer pi.deinit();

    try testing.expectEqual(@as(usize, 4), pi.messages.items.len);
    try testing.expectEqualStrings("system", pi.messages.items[0].role);
    try testing.expectEqualStrings("new instructions", pi.messages.items[0].content);
    try testing.expectEqualStrings("user", pi.messages.items[1].role);
    try testing.expectEqualStrings("assistant", pi.messages.items[2].role);
    try testing.expectEqualStrings("user", pi.messages.items[3].role);
    for (pi.messages.items[1..]) |m| {
        try testing.expect(!std.mem.eql(u8, m.role, "system"));
    }
}

test "parseInput preserves late system messages for template-aware rendering" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator,
        \\[ {"role":"user","content":"first"}, {"role":"assistant","content":"answer"},
        \\  {"role":"system","content":"runtime note"}, {"role":"user","content":"next"} ]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, "stable instructions", null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 5), pi.messages.items.len);
    try testing.expectEqualStrings("stable instructions", pi.messages.items[0].content);
    try testing.expectEqualStrings("system", pi.messages.items[3].role);
    try testing.expectEqualStrings("runtime note", pi.messages.items[3].content);
}

test "parseInput folds a non-leading system into the leading one" {
    const allocator = testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"system","content":"mid"},{"role":"user","content":"hi"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, "You are S.", null, null, null, .{}, "\n");
    defer pi.deinit();
    // Qwen's own template raises on a system that is not first, so a second
    // system must fold into the leading one instead of reaching the render.
    try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
    try testing.expectEqualStrings("system", pi.messages.items[0].role);
    try testing.expectEqualStrings("You are S.\n\nmid", pi.messages.items[0].content);
    try testing.expectEqualStrings("user", pi.messages.items[1].role);
    for (pi.messages.items[1..]) |m| {
        try testing.expect(!std.mem.eql(u8, m.role, "system"));
    }
}

test "parseInput function_call + function_call_output round-trip" {
    const json =
        \\[
        \\  {"type":"message","role":"user","content":"what's the weather?"},
        \\  {"type":"function_call","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"sf\"}"},
        \\  {"type":"function_call_output","call_id":"call_1","output":"sunny"}
        \\]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 3), pi.messages.items.len);
    try testing.expectEqualStrings("user", pi.messages.items[0].role);
    try testing.expectEqualStrings("assistant", pi.messages.items[1].role);
    try testing.expect(pi.messages.items[1].tool_calls != null);
    try testing.expectEqualStrings("call_1", pi.messages.items[1].tool_calls.?[0].id);
    try testing.expectEqualStrings("tool", pi.messages.items[2].role);
    try testing.expectEqualStrings("call_1", pi.messages.items[2].tool_call_id.?);
}

test "parseInput joins content-parts function_call_output in order" {
    // Codex's echo sends `output` as an array of content parts, never a string.
    const json =
        \\[
        \\  {"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text","text":"Wall time: 1.0 seconds"},{"type":"input_text","text":""},{"type":"input_text","text":"Title: HELLO"}]}
        \\]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 1), pi.messages.items.len);
    try testing.expectEqualStrings("tool", pi.messages.items[0].role);
    try testing.expectEqualStrings("Wall time: 1.0 seconds\nTitle: HELLO", pi.messages.items[0].content);
}

test "compaction blob round-trips through encode + parseInput" {
    const msgs = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello there" },
        .{ .role = "assistant", .content = "hi back" },
    };
    const blob = try encodeCompactionBlob(testing.allocator, &msgs);
    defer testing.allocator.free(blob);

    // Build the input array with a compaction item carrying the blob.
    const input_json = try std.fmt.allocPrint(testing.allocator,
        \\[{{"type":"compaction","id":"cmp_1","encrypted_content":"{s}"}}]
    , .{blob});
    defer testing.allocator.free(input_json);

    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, input_json, .{});
    defer parsed.deinit();

    var pi = try parseInput(testing.allocator, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();

    try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
    try testing.expectEqualStrings("user", pi.messages.items[0].role);
    try testing.expectEqualStrings("hello there", pi.messages.items[0].content);
    try testing.expectEqualStrings("assistant", pi.messages.items[1].role);
    try testing.expectEqualStrings("hi back", pi.messages.items[1].content);
}

test "compaction with malformed envelope is silently skipped" {
    // Bad base64 + bogus inner JSON shouldn't crash, just produces no messages.
    const inputs = [_][]const u8{
        \\[{"type":"compaction","encrypted_content":"!!!not-base64!!!"}]
        ,
        \\[{"type":"compaction","encrypted_content":""}]
        ,
    };
    for (inputs) |body| {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        var pi = try parseInput(testing.allocator, parsed.value, null, null, null, null, .{}, "\n");
        defer pi.deinit();
        try testing.expectEqual(@as(usize, 0), pi.messages.items.len);
    }
}

test "parseToolChoice none drops tools, required emits instruction" {
    {
        const v: std.json.Value = .{ .string = "none" };
        const tc = try parseToolChoice(testing.allocator, v, null);
        defer if (tc.instruction) |i| testing.allocator.free(i);
        try testing.expectEqual(false, tc.include_tools);
    }
    {
        const v: std.json.Value = .{ .string = "required" };
        const tc = try parseToolChoice(testing.allocator, v, null);
        defer if (tc.instruction) |i| testing.allocator.free(i);
        try testing.expectEqual(true, tc.include_tools);
        try testing.expect(tc.instruction != null);
        try testing.expect(std.mem.indexOf(u8, tc.instruction.?, "MUST") != null);
    }
}

pub fn makeTestStored(gpa: std.mem.Allocator, id: []const u8) !*StoredResponse {
    const sr = try gpa.create(StoredResponse);
    var arena = std.heap.ArenaAllocator.init(gpa);
    sr.* = .{
        .id = try arena.allocator().dupe(u8, id),
        .created_at = 0,
        .model = try arena.allocator().dupe(u8, "m"),
        .status = try arena.allocator().dupe(u8, "completed"),
        .body_json = try arena.allocator().dupe(u8, "{}"),
        .history = &[_]chat_mod.Message{},
        .arena = arena,
    };
    return sr;
}

/// Presence check that returns the reference `get` took.
fn has(store: *ResponseStore, id: []const u8) bool {
    const sr = store.get(id) orelse return false;
    sr.release();
    return true;
}

test "ResponseStore basic put/get/delete" {
    const gpa = testing.allocator;
    var store = ResponseStore.init(testing.io, gpa, 4);
    defer store.deinit();

    const sr = try makeTestStored(gpa, "resp_1");
    try store.put(sr);

    try testing.expect(has(&store, "resp_1"));
    try testing.expect(!has(&store, "missing"));
    try testing.expectEqual(true, store.delete("resp_1"));
    try testing.expect(!has(&store, "resp_1"));
}

test "ResponseStore evicts LRU at cap" {
    const gpa = testing.allocator;
    var store = ResponseStore.init(testing.io, gpa, 2);
    defer store.deinit();

    var ids: [3][]const u8 = undefined;
    inline for (0..3) |i| ids[i] = std.fmt.comptimePrint("id_{d}", .{i});
    for (ids) |id| {
        const sr = try makeTestStored(gpa, id);
        try store.put(sr);
    }
    // Cap is 2, inserted 3 — first one should be evicted
    try testing.expect(!has(&store, "id_0"));
    try testing.expect(has(&store, "id_1"));
    try testing.expect(has(&store, "id_2"));
}

test "ResponseStore.take hands the entry over and leaves the LRU consistent" {
    const gpa = testing.allocator;
    var store = ResponseStore.init(testing.io, gpa, 2);
    defer store.deinit();
    try store.put(try makeTestStored(gpa, "a"));
    try store.put(try makeTestStored(gpa, "b"));
    const a = store.take("a").?;
    defer a.release();
    try testing.expect(store.take("a") == null);
    try testing.expect(!has(&store, "a"));
    // The cap now counts one entry, and eviction walks a list that no longer holds `a`.
    try store.put(try makeTestStored(gpa, "c"));
    try store.put(try makeTestStored(gpa, "d"));
    try testing.expect(!has(&store, "b"));
    try testing.expect(has(&store, "c") and has(&store, "d"));
}

test "ResponseStore: a history held through get outlives a DELETE and an eviction" {
    const gpa = testing.allocator;
    var store = ResponseStore.init(testing.io, gpa, 1);
    defer store.deinit();
    try store.put(try makeTestStored(gpa, "a"));
    const held = store.get("a").?;
    try testing.expect(store.delete("a"));
    try store.put(try makeTestStored(gpa, "b"));
    try testing.expectEqualStrings("a", held.id);
    held.release();
}

test "reasoning replay: parallel calls match the Qwen template" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"role":"user","content":"compare"},
        \\ {"type":"reasoning","summary":[{"type":"summary_text","text":"inspect both"}]},
        \\ {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"id\":1}"},
        \\ {"type":"function_call","call_id":"c2","name":"lookup","arguments":"{\"id\":2}"},
        \\ {"type":"function_call_output","call_id":"c2","output":"second"},
        \\ {"type":"function_call_output","call_id":"c1","output":"first"},
        \\ {"type":"reasoning","content":[{"type":"reasoning_text","text":"combine "},{"type":"reasoning_text","text":"results"}]},
        \\ {"role":"assistant","content":[{"type":"output_text","text":"answer"}]},
        \\ {"role":"user","content":"continue"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    const calls = [_]chat_mod.ToolCall{
        .{ .id = "c1", .name = "lookup", .arguments = "{\"id\":1}" },
        .{ .id = "c2", .name = "lookup", .arguments = "{\"id\":2}" },
    };
    const expected = [_]chat_mod.Message{
        .{ .role = "user", .content = "compare" },
        .{ .role = "assistant", .content = "", .reasoning_content = "inspect both", .tool_calls = &calls },
        .{ .role = "tool", .content = "second", .tool_call_id = "c2" },
        .{ .role = "tool", .content = "first", .tool_call_id = "c1" },
        .{ .role = "assistant", .content = "answer", .reasoning_content = "combine results" },
        .{ .role = "user", .content = "continue" },
    };
    try testing.expectEqual(@as(usize, expected.len), pi.messages.items.len);
    try testing.expectEqualStrings("c1", pi.messages.items[1].tool_calls.?[0].id);
    try testing.expectEqualStrings("c2", pi.messages.items[1].tool_calls.?[1].id);
    try testing.expectEqualStrings("c2", pi.messages.items[2].tool_call_id.?);
    try expectReasoningTemplateEquivalent(pi.messages.items, &expected, "inspect both");
}

test "reasoning replay: reasoning-only history stays before the next user" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"role":"user","content":"first"},
        \\ {"type":"reasoning","summary":[{"type":"summary_text","text":"unfinished thought"}]},
        \\ {"role":"user","content":"second"},
        \\ {"type":"reasoning","summary":[{"type":"summary_text","text":"new thought"}]},
        \\ {"role":"assistant","content":"answer"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    const expected = [_]chat_mod.Message{
        .{ .role = "user", .content = "first" },
        .{ .role = "assistant", .content = "", .reasoning_content = "unfinished thought" },
        .{ .role = "user", .content = "second" },
        .{ .role = "assistant", .content = "answer", .reasoning_content = "new thought" },
    };
    try testing.expectEqual(@as(usize, expected.len), pi.messages.items.len);
    try expectReasoningTemplateEquivalent(pi.messages.items, &expected, "unfinished thought");
}

test "reasoning replay: an opaque or malformed reasoning item is dropped, the rest of the history stays" {
    const a = testing.allocator;
    for ([_][]const u8{
        \\{"type":"reasoning","encrypted_content":"opaque","summary":[]}
        ,
        \\{"type":"reasoning","encrypted_content":"opaque","summary":[{"type":"summary_text","text":"only a summary"}]}
        ,
        \\{"type":"reasoning","summary":"invalid"}
        ,
        \\{"type":"reasoning","content":[{"type":"unknown","text":"lost"}]}
        ,
        \\{"type":"reasoning","encrypted_content":17}
        ,
    }) |bad| {
        const json = try std.fmt.allocPrint(a, "[{{\"role\":\"user\",\"content\":\"hi\"}},{s},{{\"role\":\"assistant\",\"content\":\"hello\"}}]", .{bad});
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        var pi = try parseInput(a, parsed.value, null, null, null, null, .{}, "\n");
        defer pi.deinit();
        try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
        try testing.expectEqualStrings("hello", pi.messages.items[1].content);
        try testing.expect(pi.messages.items[1].reasoning_content == null);
    }
}

test "reasoning replay: emitted plaintext round trips without changing bytes" {
    const a = testing.allocator;
    var buffer = std.ArrayList(u8).empty;
    defer buffer.deinit(a);
    try buffer.append(a, '[');
    try appendReasoningItem(a, &buffer, "rs_1", "line one\nline \"two\"\n");
    try buffer.append(a, ']');
    const parsed = try std.json.parseFromSlice(std.json.Value, a, buffer.items, .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 1), pi.messages.items.len);
    try testing.expectEqualStrings("line one\nline \"two\"\n", pi.messages.items[0].reasoning_content.?);
}

test "reasoning replay: native history null content retains plaintext summary" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"reasoning","id":"rs_native","content":null,"encrypted_content":null,"summary":[{"type":"summary_text","text":"native retained thought"}]},
        \\ {"role":"assistant","content":"answer"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 1), pi.messages.items.len);
    try testing.expectEqualStrings("native retained thought", pi.messages.items[0].reasoning_content.?);
    try testing.expectEqualStrings("answer", pi.messages.items[0].content);
}

test "reasoning replay: explicit plaintext content takes precedence over summary" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"reasoning","encrypted_content":"","content":[{"type":"text","text":"full reasoning"}],"summary":[{"type":"summary_text","text":"short summary"}]},
        \\ {"role":"assistant","content":"answer"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 1), pi.messages.items.len);
    try testing.expectEqualStrings("full reasoning", pi.messages.items[0].reasoning_content.?);
    try testing.expectEqualStrings("answer", pi.messages.items[0].content);
}

test "reasoning replay: empty and consecutive reasoning never cross a boundary" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"role":"user","content":"question"},
        \\ {"type":"reasoning","summary":[]},
        \\ {"type":"reasoning","summary":[{"type":"summary_text","text":"one"}]},
        \\ {"type":"reasoning","summary":[{"type":"summary_text","text":"two"}]},
        \\ {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{}"},
        \\ {"type":"function_call_output","call_id":"c1","output":"done"},
        \\ {"role":"assistant","content":"final"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 6), pi.messages.items.len);
    try testing.expectEqualStrings("", pi.messages.items[1].reasoning_content.?);
    try testing.expectEqualStrings("one", pi.messages.items[2].reasoning_content.?);
    try testing.expectEqualStrings("two", pi.messages.items[3].reasoning_content.?);
    try testing.expectEqualStrings("c1", pi.messages.items[3].tool_calls.?[0].id);
    try testing.expect(pi.messages.items[5].reasoning_content == null);
}

fn expectReasoningTemplateEquivalent(actual: []const chat_mod.Message, expected: []const chat_mod.Message, thought: []const u8) !void {
    const a = testing.allocator;
    const config = chat_mod.ChatConfig{
        .chat_template = @embedFile("../../../fixtures/qwen38_chat_template.jinja"),
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
        .chat_template_kwargs = "{\"preserve_thinking\":true}",
    };
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}}}}}]";
    const rendered = try chat_mod.renderChatTemplate(a, actual, &config, tools, null, true, "xhigh", false);
    defer a.free(rendered);
    const reference = try chat_mod.renderChatTemplate(a, expected, &config, tools, null, true, "xhigh", false);
    defer a.free(reference);
    try testing.expectEqualStrings(reference, rendered);
    try testing.expect(std.mem.indexOf(u8, rendered, thought) != null);
    try testing.expect(std.mem.indexOf(u8, rendered, "<|im_start|>assistant\n<think>\n") != null);
    try testing.expect(std.mem.indexOf(u8, rendered, "<function=example_function_name>") != null);
}

test "makeId: 144-bit CSPRNG body as base64url, no clock or counter" {
    const a = testing.allocator;
    const first = try makeId(testing.io, a, "toolu");
    defer a.free(first);
    const second = try makeId(testing.io, a, "toolu");
    defer a.free(second);
    try testing.expectEqual(@as(usize, "toolu_".len + 24), first.len);
    try testing.expect(std.mem.startsWith(u8, first, "toolu_"));
    try testing.expect(!std.mem.eql(u8, first, second));
    const body = first["toolu_".len..];
    const dec = std.base64.url_safe_no_pad.Decoder;
    try testing.expectEqual(@as(usize, 18), try dec.calcSizeForSlice(body));
    var raw: [18]u8 = undefined;
    try dec.decode(&raw, body);
    var run: usize = 0;
    for (first) |c| {
        run = if (c >= '0' and c <= '9') run + 1 else 0;
        try testing.expect(run < 13);
    }
}

test "custom apply_patch is offered and replayed as a string input" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\{"tools":[{"type":"custom","name":"apply_patch","description":"Edit files"}],
        \\ "input":[{"type":"custom_tool_call","name":"apply_patch","call_id":"c","input":"a\nb"},
        \\          {"type":"custom_tool_call_output","call_id":"c","output":"ok"}]}
    , .{});
    defer parsed.deinit();
    const tools = try buildToolsJson(a, parsed.value.object.get("tools").?.array, null);
    defer a.free(tools);
    const defs = try std.json.parseFromSlice(std.json.Value, a, tools, .{});
    defer defs.deinit();
    try testing.expectEqual(1, defs.value.array.items.len);
    const def = defs.value.array.items[0].object.get("function").?.object;
    try testing.expectEqualStrings("apply_patch", def.get("name").?.string);
    try testing.expect(def.get("parameters").?.object.get("properties").?.object.contains("input"));
    const input = parsed.value.object.get("input").?;
    var pi = try parseInput(a, input, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    try testing.expectEqual(2, pi.messages.items.len);
    try testing.expectEqualStrings("{\"input\":\"a\\nb\"}", pi.messages.items[0].tool_calls.?[0].arguments);
    try testing.expectEqualStrings("c", pi.messages.items[1].tool_call_id.?);
    try testing.expectEqualStrings("ok", pi.messages.items[1].content);
}

test "custom apply_patch does not shadow a function or a namespace member" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"custom","name":"apply_patch"},{"type":"function","name":"apply_patch","parameters":{"type":"object","properties":{"diff":{"type":"string"}}}},{"type":"custom","name":"unrelated"}]
    , .{});
    defer parsed.deinit();
    var aliases = NamespaceAliases.init(a);
    defer freeNamespaceAliases(a, &aliases);
    const tools = try buildToolsJson(a, parsed.value.array, &aliases);
    defer a.free(tools);
    try testing.expect(!aliases.custom_patch);
    const defs = try std.json.parseFromSlice(std.json.Value, a, tools, .{});
    defer defs.deinit();
    try testing.expectEqual(1, defs.value.array.items.len);
    try testing.expect(defs.value.array.items[0].object.get("function").?.object.get("parameters").?.object.get("properties").?.object.contains("diff"));
    const ns = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"namespace","name":"demo","tools":[{"type":"function","name":"apply_patch"}]},{"type":"custom","name":"apply_patch"}]
    , .{});
    defer ns.deinit();
    const names = try buildToolsJson(a, ns.value.array, &aliases);
    defer a.free(names);
    try testing.expect(aliases.custom_patch);
    try testing.expect(splitNamespaceToolName(&aliases, "apply_patch") == null);
    try testing.expectEqualStrings("demo", splitNamespaceToolName(&aliases, "demo__apply_patch").?.namespace);
}

test "required tool choice never forces a namespace container as a function" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator,
        \\[{"type":"namespace","name":"mcp__demo__","tools":[{"type":"function","name":"get_weather"}]}]
    , .{});
    defer parsed.deinit();
    const tc = try parseToolChoice(testing.allocator, .{ .string = "required" }, parsed.value);
    defer if (tc.instruction) |ins| testing.allocator.free(ins);
    try testing.expect(tc.forced.? == .any);
}

test "custom apply_patch keeps only paired results across turns" {
    const a = testing.allocator;
    const history = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"custom_tool_call","name":"other","call_id":"x","input":"other"},
        \\ {"type":"custom_tool_call","name":"apply_patch","call_id":"p","input":"patch"},
        \\ {"type":"custom_tool_call_output","call_id":"x","output":"unrelated"}]
    , .{});
    defer history.deinit();
    var first = try parseInput(a, history.value, null, null, null, null, .{}, "\n");
    defer first.deinit();
    try testing.expectEqual(1, first.messages.items.len);
    try testing.expect(!first.has_current_tool_output);
    const next = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"type":"custom_tool_call_output","call_id":"missing","output":"orphan"},
        \\ {"type":"custom_tool_call_output","call_id":"p","output":"applied"}]
    , .{});
    defer next.deinit();
    var second = try parseInput(a, next.value, null, first.messages.items, null, null, .{}, "\n");
    defer second.deinit();
    try testing.expectEqual(2, second.messages.items.len);
    try testing.expect(second.has_current_tool_output);
    try testing.expectEqualStrings("applied", second.messages.items[1].content);
}

test "parseInput: a turn's message and parallel calls are one assistant turn" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"role":"user","content":"compare"},
        \\ {"role":"assistant","content":[{"type":"output_text","text":"checking both"}]},
        \\ {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"id\":1}"},
        \\ {"type":"function_call","call_id":"c2","name":"lookup","arguments":"{\"id\":2}"},
        \\ {"type":"function_call_output","call_id":"c1","output":"first"},
        \\ {"type":"function_call_output","call_id":"c2","output":"second"},
        \\ {"type":"function_call","call_id":"c3","name":"lookup","arguments":"{}"},
        \\ {"type":"function_call","call_id":"c4","name":"lookup","arguments":"{}"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, null, .{}, "\n");
    defer pi.deinit();
    const roles = [_][]const u8{ "user", "assistant", "tool", "tool", "assistant" };
    try testing.expectEqual(roles.len, pi.messages.items.len);
    for (roles, pi.messages.items) |role, m| try testing.expectEqualStrings(role, m.role);
    const turn = pi.messages.items[1];
    try testing.expectEqualStrings("checking both", turn.content);
    try testing.expectEqual(@as(usize, 2), turn.tool_calls.?.len);
    try testing.expectEqualStrings("c2", turn.tool_calls.?[1].id);
    try testing.expectEqual(@as(usize, 2), pi.messages.items[4].tool_calls.?.len);
}
