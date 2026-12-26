//! Translate Chat Completions requests, responses and streams for Anthropic Messages.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const eq = std.mem.eql;

fn get(v: Value, key: []const u8) Value {
    if (v != .object) return .null;
    return v.object.get(key) orelse .null;
}

fn str(v: Value) ![]const u8 {
    return if (v == .string) v.string else error.InvalidRequest;
}

fn list(v: Value) ![]const Value {
    return if (v == .array) v.array.items else error.InvalidRequest;
}

fn string(s: []const u8) Value {
    return .{ .string = s };
}

fn obj(a: Allocator, fields: anytype) !Value {
    var v = Value{ .object = .empty };
    inline for (@typeInfo(@TypeOf(fields)).@"struct".field_names) |f| {
        const field: Value = @field(fields, f);
        if (field != .null) try v.object.put(a, f, field);
    }
    return v;
}

fn encode(a: Allocator, v: anytype) ![]const u8 {
    return std.json.Stringify.valueAlloc(a, v, .{});
}

fn parse(a: Allocator, bytes: []const u8) !Value {
    return std.json.parseFromSliceLeaky(Value, a, bytes, .{}) catch return error.InvalidRequest;
}

fn blocks(a: Allocator, content: Value, dest: *std.json.Array) !void {
    if (content == .null) return;
    if (content == .string) {
        if (content.string.len != 0) try dest.append(try obj(a, .{ .type = string("text"), .text = content }));
        return;
    }
    for (try list(content)) |part| {
        const kind = try str(get(part, "type"));
        if (eq(u8, kind, "text")) {
            try dest.append(part);
        } else if (eq(u8, kind, "image_url")) {
            const url = try str(get(get(part, "image_url"), "url"));
            const source = if (std.mem.startsWith(u8, url, "data:")) blk: {
                const end = std.mem.indexOf(u8, url, ";base64,") orelse return error.InvalidRequest;
                break :blk try obj(a, .{ .type = string("base64"), .media_type = string(url[5..end]), .data = string(url[end + 8 ..]) });
            } else try obj(a, .{ .type = string("url"), .url = string(url) });
            try dest.append(try obj(a, .{ .type = string("image"), .source = source, .cache_control = get(part, "cache_control") }));
        } else return error.InvalidRequest;
    }
}

pub const Request = struct { body: []const u8, include_usage: bool };

// Request objects share an arena. Streaming events use separate scratch storage.
pub fn request(a: Allocator, auto_cache: bool, body: []const u8) !Request {
    const src = try parse(a, body);
    if (src != .object) return error.InvalidRequest;
    if (@import("completions.zig").nChoicesRejectReason(src.object) != null) return error.UnsupportedChoices;
    var max = get(src, "max_completion_tokens");
    if (max == .null) max = get(src, "max_tokens");
    if (max == .null) max = .{ .integer = 4096 };
    var out = try obj(a, .{ .model = get(src, "model"), .max_tokens = max, .stream = get(src, "stream"), .cache_control = get(src, "cache_control") });
    const stop = get(src, "stop");
    if (stop != .null) {
        const entries = if (stop == .string) &[_]Value{stop} else try list(stop);
        var sequences = std.json.Array.init(a);
        for (entries) |entry| {
            if ((try str(entry)).len > 0) try sequences.append(entry);
        }
        if (sequences.items.len > 0) try out.object.put(a, "stop_sequences", .{ .array = sequences });
    }
    const temperature = get(src, "temperature");
    if (temperature != .null) {
        try out.object.put(a, "temperature", temperature);
    } else if (get(src, "top_p") != .null) {
        try out.object.put(a, "top_p", get(src, "top_p"));
    }

    const format = get(src, "response_format");
    if (format != .null) {
        const kind = str(get(format, "type")) catch return error.UnsupportedFormat;
        if (eq(u8, kind, "json_schema")) {
            const schema = get(get(format, "json_schema"), "schema");
            if (schema != .object) return error.UnsupportedFormat;
            const spec = try obj(a, .{ .type = string("json_schema"), .schema = schema });
            try out.object.put(a, "output_config", try obj(a, .{ .format = spec }));
        } else if (!eq(u8, kind, "text")) return error.UnsupportedFormat;
    }
    try addMessages(a, src, &out);
    try addTools(a, src, &out);
    if (auto_cache and !src.object.contains("cache_control") and !hasBreakpoints(out)) {
        try out.object.put(a, "cache_control", try obj(a, .{ .type = string("ephemeral") }));
    }
    const usage = get(get(src, "stream_options"), "include_usage");
    return .{ .body = try encode(a, out), .include_usage = usage == .bool and usage.bool };
}

// Explicit breakpoints take priority to avoid exceeding the upstream limit.
fn hasBreakpoints(root: Value) bool {
    for ([_][]const u8{ "system", "tools", "messages" }) |key| {
        const entries = get(root, key);
        if (entries != .array) continue;
        for (entries.array.items) |entry| {
            if (get(entry, "cache_control") != .null) return true;
            const content = get(entry, "content");
            if (content == .array) for (content.array.items) |block| {
                if (get(block, "cache_control") != .null) return true;
            };
        }
    }
    return false;
}

fn addMessages(a: Allocator, src: Value, out: *Value) !void {
    var system = std.json.Array.init(a);
    var messages = std.json.Array.init(a);
    var previous_tool = false;
    for (try list(get(src, "messages"))) |msg| {
        const role = try str(get(msg, "role"));
        const content = get(msg, "content");
        if (eq(u8, role, "system") or eq(u8, role, "developer")) {
            try blocks(a, content, &system);
            continue;
        }
        var parts = std.json.Array.init(a);
        const tool = eq(u8, role, "tool");
        if (tool) {
            const id = try str(get(msg, "tool_call_id"));
            var result = content;
            if (content == .array) {
                var converted = std.json.Array.init(a);
                try blocks(a, content, &converted);
                result = .{ .array = converted };
            }
            const block = try obj(a, .{
                .type = string("tool_result"),
                .tool_use_id = string(id),
                .content = result,
                .cache_control = get(msg, "cache_control"),
            });
            // Parallel tool results must share a single user message.
            if (previous_tool) {
                const last = messages.items[messages.items.len - 1];
                try last.object.getPtr("content").?.array.append(block);
                continue;
            }
            try parts.append(block);
        } else {
            try blocks(a, content, &parts);
            const calls = get(msg, "tool_calls");
            if (calls != .null) for (try list(calls)) |call| {
                const f = get(call, "function");
                const input = try parse(a, try str(get(f, "arguments")));
                if (input != .object) return error.InvalidRequest;
                try parts.append(try obj(a, .{ .type = string("tool_use"), .id = get(call, "id"), .name = get(f, "name"), .input = input }));
            };
        }
        previous_tool = tool;
        try messages.append(try obj(a, .{ .role = string(if (tool) "user" else role), .content = Value{ .array = parts } }));
    }
    if (system.items.len > 0) try out.object.put(a, "system", .{ .array = system });
    try out.object.put(a, "messages", .{ .array = messages });
}

fn addTools(a: Allocator, src: Value, out: *Value) !void {
    const tools = get(src, "tools");
    if (tools != .null) {
        var definitions = std.json.Array.init(a);
        for (try list(tools)) |tool| {
            const f = get(tool, "function");
            var schema = get(f, "parameters");
            if (schema == .null) schema = try obj(a, .{ .type = string("object") });
            try definitions.append(try obj(a, .{
                .name = get(f, "name"),
                .description = get(f, "description"),
                .input_schema = schema,
                .strict = get(f, "strict"),
                .cache_control = get(tool, "cache_control"),
            }));
        }
        try out.object.put(a, "tools", .{ .array = definitions });
    }
    const choice = get(src, "tool_choice");
    if (choice != .null or (tools != .null and get(src, "parallel_tool_calls") == .bool)) {
        const kind = if (choice == .object) "tool" else if (choice == .null) "auto" else try str(choice);
        var selection = try obj(a, .{ .type = string(if (eq(u8, kind, "required")) "any" else kind), .name = get(get(choice, "function"), "name") });
        const parallel = get(src, "parallel_tool_calls");
        if (parallel == .bool and !eq(u8, kind, "none")) try selection.object.put(a, "disable_parallel_tool_use", .{ .bool = !parallel.bool });
        try out.object.put(a, "tool_choice", selection);
    }
}

fn finish(r: []const u8) []const u8 {
    if (eq(u8, r, "tool_use")) return "tool_calls";
    if (eq(u8, r, "max_tokens") or eq(u8, r, "model_context_window_exceeded")) return "length";
    if (eq(u8, r, "refusal")) return "content_filter";
    return "stop";
}

const Usage = struct {
    input: u32 = 0,
    created: u32 = 0,
    cached: u32 = 0,
    output: u32 = 0,

    fn update(self: *Usage, v: Value) !void {
        // message_delta may only report output tokens. Keep cache counts from message_start.
        inline for (.{ "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens" }, .{ &self.input, &self.created, &self.cached, &self.output }) |key, dest| {
            const value = get(v, key);
            if (value == .integer) dest.* = std.math.cast(u32, value.integer) orelse return error.InvalidUsage;
        }
    }

    fn asJson(self: Usage, a: Allocator) !Value {
        const prompt = @as(u64, self.input) + self.created + self.cached;
        if (prompt + self.output > std.math.maxInt(u32)) return error.InvalidUsage;
        const data = try @import("format.zig").formatChatUsage(a, @intCast(prompt), self.output, self.cached, "");
        return parse(a, data);
    }
};

fn requiredString(v: Value, key: []const u8) ![]const u8 {
    const value = get(v, key);
    if (value != .string or value.string.len == 0) return error.InvalidEvent;
    return value.string;
}

fn validateTool(block: Value) !void {
    const id = get(block, "id");
    const name = get(block, "name");
    if (id != .string or id.string.len == 0 or name != .string or name.string.len == 0 or get(block, "input") != .object) return error.InvalidEvent;
}

fn blockIndex(event: Value) !i64 {
    const index = get(event, "index");
    if (index != .integer or index.integer < 0) return error.InvalidEvent;
    return index.integer;
}

pub fn response(a: Allocator, body: []const u8, created: i64) ![]const u8 {
    const msg = try parse(a, body);
    const id = try requiredString(msg, "id");
    const model = try requiredString(msg, "model");
    const reason = try requiredString(msg, "stop_reason");
    var text: std.ArrayList(u8) = .empty;
    var calls = std.json.Array.init(a);
    for (try list(get(msg, "content"))) |part| {
        const kind = try str(get(part, "type"));
        if (eq(u8, kind, "text")) {
            try text.appendSlice(a, try str(get(part, "text")));
        } else if (eq(u8, kind, "tool_use")) {
            try validateTool(part);
            const f = try obj(a, .{ .name = get(part, "name"), .arguments = string(try encode(a, get(part, "input"))) });
            try calls.append(try obj(a, .{ .type = string("function"), .id = get(part, "id"), .function = f }));
        }
    }
    var message = try obj(a, .{ .role = string("assistant"), .content = string(text.items) });
    if (calls.items.len > 0) try message.object.put(a, "tool_calls", .{ .array = calls });
    var usage = Usage{};
    try usage.update(get(msg, "usage"));
    return encode(a, .{
        .id = id,
        .model = model,
        .object = "chat.completion",
        .created = created,
        .usage = try usage.asJson(a),
        .choices = .{.{ .index = 0, .message = message, .finish_reason = finish(reason) }},
    });
}

pub const Stream = struct {
    arena: Allocator,
    created: i64,
    include_usage: bool,
    id: []const u8 = "",
    model: []const u8 = "",
    usage: Usage = .{},
    tool_count: usize = 0,
    arguments: std.ArrayList(u8) = .empty,
    block_index: ?i64 = null,
    block_kind: enum { text, tool, other } = .other,
    scratch: std.heap.ArenaAllocator = .init(std.heap.page_allocator),
    tool_id: []const u8 = "",
    tool_name: []const u8 = "",
    stop_reason: ?[]const u8 = null,
    done: bool = false,
    pending: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *Stream) void {
        self.scratch.deinit();
    }

    pub fn feed(self: *Stream, bytes: []const u8, conn: anytype) !void {
        var rest = bytes;
        while (!self.done) {
            const nl = std.mem.indexOfScalar(u8, rest, '\n');
            const part = rest[0 .. nl orelse rest.len];
            if (self.pending.items.len + part.len > 8 << 20) return error.EventTooLarge;
            try self.pending.appendSlice(self.arena, part);
            if (nl == null) return;
            rest = rest[nl.? + 1 ..];
            defer self.pending.clearRetainingCapacity();
            const line = self.pending.items;
            if (!std.mem.startsWith(u8, line, "data:")) continue;
            defer _ = self.scratch.reset(.{ .retain_with_limit = 64 * 1024 });
            const a = self.scratch.allocator();
            const event = try parse(a, std.mem.trim(u8, line[5..], " \t\r"));
            try self.send(a, event, conn);
        }
    }

    fn send(self: *Stream, a: Allocator, event: Value, conn: anytype) !void {
        const kind = try str(get(event, "type"));
        var delta = Value{ .object = .empty };

        if (eq(u8, kind, "message_start")) {
            if (self.id.len != 0) return error.InvalidEvent;
            const msg = get(event, "message");
            self.id = try self.arena.dupe(u8, try requiredString(msg, "id"));
            self.model = try self.arena.dupe(u8, try requiredString(msg, "model"));
            try self.usage.update(get(msg, "usage"));
            try delta.object.put(a, "role", string("assistant"));
        } else if (eq(u8, kind, "content_block_start")) {
            if (self.id.len == 0 or self.block_index != null or self.stop_reason != null) return error.InvalidEvent;
            const block = get(event, "content_block");
            self.block_index = try blockIndex(event);
            const typ = try str(get(block, "type"));
            if (eq(u8, typ, "text")) {
                self.block_kind = .text;
                const initial = try str(get(block, "text"));
                if (initial.len == 0) return;
                try delta.object.put(a, "content", string(initial));
            } else if (eq(u8, typ, "tool_use")) {
                self.block_kind = .tool;
                try validateTool(block);
                self.arguments.clearRetainingCapacity();
                // Some providers send all arguments in the opening block.
                const input = get(block, "input");
                if (input.object.count() != 0) try self.arguments.appendSlice(self.arena, try encode(a, input));
                self.tool_id = try self.arena.dupe(u8, get(block, "id").string);
                self.tool_name = try self.arena.dupe(u8, get(block, "name").string);
                return;
            } else {
                self.block_kind = .other;
                return;
            }
        } else if (eq(u8, kind, "content_block_stop")) {
            if (try blockIndex(event) != self.block_index) return error.InvalidEvent;
            self.block_index = null;
            if (self.block_kind != .tool) return;
            const json = if (self.arguments.items.len == 0) "{}" else std.mem.trim(u8, self.arguments.items, " \r\n\t");
            if (json.len == 0 or json[0] != '{' or !try std.json.validate(a, json)) return error.InvalidEvent;
            const f = try obj(a, .{ .name = string(self.tool_name), .arguments = string(json) });
            var calls = std.json.Array.init(a);
            try calls.append(try obj(a, .{ .index = Value{ .integer = @intCast(self.tool_count) }, .id = string(self.tool_id), .type = string("function"), .function = f }));
            try delta.object.put(a, "tool_calls", .{ .array = calls });
            self.tool_count += 1;
        } else if (eq(u8, kind, "content_block_delta")) {
            if (try blockIndex(event) != self.block_index) return error.InvalidEvent;
            const d = get(event, "delta");
            const t = try str(get(d, "type"));
            if (eq(u8, t, "text_delta")) {
                if (self.block_kind != .text) return error.InvalidEvent;
                try delta.object.put(a, "content", string(try str(get(d, "text"))));
            } else if (eq(u8, t, "input_json_delta")) {
                if (self.block_kind != .tool) return error.InvalidEvent;
                const fragment = try str(get(d, "partial_json"));
                if (fragment.len == 0) return;
                if (self.arguments.items.len + fragment.len > 8 << 20) return error.EventTooLarge;
                try self.arguments.appendSlice(self.arena, fragment);
                return;
            } else return;
        } else if (eq(u8, kind, "message_delta")) {
            if (self.id.len == 0 or self.block_index != null) return error.InvalidEvent;
            self.stop_reason = finish(try requiredString(get(event, "delta"), "stop_reason"));
            try self.usage.update(get(event, "usage"));
            // Clients may dispatch tools on finish_reason. Wait for message_stop.
            return;
        } else if (eq(u8, kind, "message_stop")) {
            if (self.block_index != null or self.stop_reason == null or self.id.len == 0) return error.InvalidEvent;
        } else if (eq(u8, kind, "error")) {
            if (get(get(event, "error"), "message") != .string) return error.InvalidEvent;
            try writeEvent(a, conn, event);
            self.done = true;
            return;
        } else return;
        const stopping = eq(u8, kind, "message_stop");
        const usage = if (stopping and self.include_usage) try self.usage.asJson(a) else null;
        try writeEvent(a, conn, .{
            .id = self.id,
            .object = "chat.completion.chunk",
            .created = self.created,
            .model = self.model,
            .choices = .{.{ .index = 0, .delta = delta, .finish_reason = if (stopping) self.stop_reason else null }},
        });
        if (stopping) {
            if (usage) |value| try writeEvent(a, conn, .{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = self.model,
                .choices = [_]Value{},
                .usage = value,
            });
            try conn.writeAll("data: [DONE]\n\n");
            self.done = true;
        }
    }

    fn writeEvent(a: Allocator, conn: anytype, value: anytype) !void {
        const json = try encode(a, value);
        try conn.writeAll(try std.fmt.allocPrint(a, "data: {s}\n\n", .{json}));
    }
};

test "providers: Messages preserves cache breakpoints and rejects invalid tool input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const result = try request(a, true,
        \\{"model":"x","messages":[{"role":"developer","content":[{"type":"text","text":"rules","cache_control":{"type":"ephemeral"}}]},{"role":"user","content":"hi"}],"stop":"end","tool_choice":"required"}
    );
    const result_obj = (try std.json.parseFromSliceLeaky(std.json.Value, a, result.body, .{})).object;
    try std.testing.expect(!result_obj.contains("cache_control"));
    try std.testing.expectEqualStrings("ephemeral", result_obj.get("system").?.array.items[0].object.get("cache_control").?.object.get("type").?.string);
    try std.testing.expectEqualStrings("any", result_obj.get("tool_choice").?.object.get("type").?.string);
    try std.testing.expectEqualStrings("end", result_obj.get("stop_sequences").?.array.items[0].string);
    try std.testing.expectError(error.InvalidRequest, request(a, false,
        \\{"model":"x","messages":[{"role":"assistant","tool_calls":[{"id":"t","function":{"name":"f","arguments":"[]"}}]}]}
    ));
}

test "providers: fragmented SSE completes empty arguments and never marks an error done" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var stream = Stream{ .arena = arena.allocator(), .created = 1, .include_usage = false };
    defer stream.deinit();
    var sink = std.Io.Writer.Allocating.init(arena.allocator());
    const input =
        \\data: {"type":"message_start","message":{"id":"m","model":"x"}}
        \\data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"now","id":"t","input":{}}}
        \\
        \\data: {"type":"content_block_stop","index":0}
        \\
        \\data: {"type":"error","error":{"message":"overloaded"}}
        \\
        \\data: {"type":"message_stop"}
        \\
    ;
    for (0..input.len) |i| try stream.feed(input[i..][0..1], &sink.writer);
    const output = sink.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "\"arguments\":\"{}\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, output, "overloaded") != null);
    try std.testing.expect(std.mem.indexOf(u8, output, "[DONE]") == null);
}

test "providers: parallel tool results preserve image sources, cache controls and sampling" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const req = try request(a, false,
        \\{"model":"x","temperature":0.4,"top_p":0.9,"messages":[
        \\{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.org/a.png"},"cache_control":{"type":"ephemeral"}}]},
        \\{"role":"assistant","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{}"}},{"id":"b","function":{"name":"g","arguments":"{}"}}]},
        \\{"role":"tool","tool_call_id":"a","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,YWJj"}}],"cache_control":{"type":"ephemeral"}},
        \\{"role":"tool","tool_call_id":"b","content":"ok"},
        \\{"role":"assistant","content":"done"},{"role":"user","content":"again"}]}
    );
    const root = try parse(a, req.body);
    try std.testing.expect(get(root, "top_p") == .null and get(root, "temperature").float == 0.4);
    const messages = try list(get(root, "messages"));
    const pic = (try list(get(messages[0], "content")))[0];
    try std.testing.expectEqualStrings("https://example.org/a.png", try str(get(get(pic, "source"), "url")));
    try std.testing.expect(get(pic, "cache_control") == .object);
    const results = try list(get(messages[2], "content"));
    try std.testing.expectEqual(@as(usize, 2), results.len);
    try std.testing.expectEqualStrings("b", try str(get(results[1], "tool_use_id")));
    try std.testing.expect(get(results[0], "cache_control") == .object);
    const src = get((try list(get(results[0], "content")))[0], "source");
    try std.testing.expectEqualStrings("image/png", try str(get(src, "media_type")));
    try std.testing.expectEqualStrings("YWJj", try str(get(src, "data")));
    try std.testing.expectEqualStrings("again", try str(get((try list(get(messages[4], "content")))[0], "text")));
}

test "providers: an unfinished JSON argument invalidates the tool block" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var stream = Stream{ .arena = arena.allocator(), .created = 1, .include_usage = false };
    defer stream.deinit();
    var sink = std.Io.Writer.Allocating.init(arena.allocator());
    const input =
        \\data: {"type":"message_start","message":{"id":"m","model":"x"}}
        \\data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"now","id":"t","input":{}}}
        \\data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}
        \\data: {"type":"content_block_stop","index":0}
        \\
    ;
    try std.testing.expectError(error.InvalidEvent, stream.feed(input, &sink.writer));
}

test "providers: nonstreaming tool use requires identity and an object input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        \\{"type":"tool_use","name":"clock","input":{}}
        ,
        \\{"type":"tool_use","id":"t","name":"","input":{}}
        ,
        \\{"type":"tool_use","id":"t","name":"clock"}
        ,
        \\{"type":"tool_use","id":"t","name":"clock","input":[]}
    }) |block| {
        const body = try std.fmt.allocPrint(a, "{{\"id\":\"m\",\"model\":\"x\",\"content\":[{s}],\"stop_reason\":\"tool_use\"}}", .{block});
        try std.testing.expectError(error.InvalidEvent, response(a, body, 1));
    }
}

test "providers: reject mismatched tool block indices before forwarding arguments" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        \\data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{}"}}
        \\
        ,
        \\data: {"type":"content_block_stop","index":2}
        \\
    }) |event| {
        var stream = Stream{ .arena = a, .created = 1, .include_usage = false };
        defer stream.deinit();
        var sink = std.Io.Writer.Allocating.init(a);
        try stream.feed(
            \\data: {"type":"message_start","message":{"id":"m","model":"x"}}
            \\data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","name":"clock","id":"t","input":{}}}
            \\
        , &sink.writer);
        const before = sink.written().len;
        try std.testing.expectError(error.InvalidEvent, stream.feed(event, &sink.writer));
        try std.testing.expectEqual(before, sink.written().len);
    }
}

test "providers: skip empty stop sequences without dropping whitespace" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const empty = try request(a, false,
        \\{"model":"x","messages":[],"stop":""}
    );
    try std.testing.expect(get(try parse(a, empty.body), "stop_sequences") == .null);
    const mixed = try request(a, false,
        \\{"model":"x","messages":[],"stop":[""," ","end",""]}
    );
    const stops = try list(get(try parse(a, mixed.body), "stop_sequences"));
    try std.testing.expectEqual(@as(usize, 2), stops.len);
    try std.testing.expectEqualStrings(" ", stops[0].string);
    try std.testing.expectEqualStrings("end", stops[1].string);
}

test "providers: a tool with initial input retains it instead of emitting empty arguments" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var stream = Stream{ .arena = arena.allocator(), .created = 1, .include_usage = false };
    defer stream.deinit();
    var sink = std.Io.Writer.Allocating.init(arena.allocator());
    try stream.feed(
        \\data: {"type":"message_start","message":{"id":"m","model":"x"}}
        \\data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"clock","id":"t","input":{"zone":"UTC"}}}
        \\data: {"type":"content_block_stop","index":0}
        \\
    , &sink.writer);
    try std.testing.expect(std.mem.indexOf(u8, sink.written(), "UTC") != null);
    try std.testing.expect(std.mem.indexOf(u8, sink.written(), "\"arguments\":\"{}\"") == null);
}

test "providers: tool argument chunks stay private until validated" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var stream = Stream{ .arena = arena.allocator(), .created = 1, .include_usage = false };
    defer stream.deinit();
    var sink = std.Io.Writer.Allocating.init(arena.allocator());
    try stream.feed(
        \\data: {"type":"message_start","message":{"id":"m","model":"x"}}
        \\data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"now","id":"t","input":{}}}
        \\data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}
        \\
    , &sink.writer);
    try std.testing.expect(std.mem.indexOf(u8, sink.written(), "city") == null);
    try stream.feed(
        \\data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"LA\"}"}}
        \\data: {"type":"content_block_stop","index":0}
        \\
    , &sink.writer);
    try std.testing.expect(std.mem.indexOf(u8, sink.written(), "{\\\"city\\\":\\\"LA\\\"}") != null);
}

test "providers: incomplete Messages envelopes do not produce a completion" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{
        \\{"content":[],"stop_reason":"end_turn"}
        ,
        \\{"id":"m","model":"x","content":[{"type":"text","text":"partial"}]}
    }) |body| try std.testing.expectError(error.InvalidEvent, response(arena.allocator(), body, 1));
}

test "providers: a text block must close before the stream can finish" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var stream = Stream{ .arena = arena.allocator(), .created = 1, .include_usage = false };
    defer stream.deinit();
    var sink = std.Io.Writer.Allocating.init(arena.allocator());
    try std.testing.expectError(error.InvalidEvent, stream.feed(
        \\data: {"type":"message_start","message":{"id":"m","model":"x"}}
        \\data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"partial"}}
        \\data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}
        \\data: {"type":"message_stop"}
        \\
    , &sink.writer));
    try std.testing.expect(std.mem.indexOf(u8, sink.written(), "[DONE]") == null);
}

test "providers: a stream cannot finish before its message starts" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var stream = Stream{ .arena = arena.allocator(), .created = 1, .include_usage = false };
    defer stream.deinit();
    var sink = std.Io.Writer.Allocating.init(arena.allocator());
    try std.testing.expectError(error.InvalidEvent, stream.feed(
        \\data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}
        \\
    , &sink.writer));
}
