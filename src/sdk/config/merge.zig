//! A config.json with overrides deep-merged in (`--config-overrides`, a plugin that re-binds a trunk).

const std = @import("std");
const log = @import("../util/log.zig");
const json_text = @import("../util/json_text.zig");

/// Deep-merge `overrides` into a config.json document: objects merge key by key
/// — so `{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4}}}`
/// keeps every sibling it passes through, exactly like vLLM's
/// `_apply_dict_overrides` — and anything else replaces. The whole merge lives
/// in an arena that dies before this returns; only the re-serialized bytes (in
/// `allocator`) escape. `layer` names where the overrides came from, so a
/// refusal points at the setting the reader can actually edit.
pub fn mergeConfigJson(allocator: std.mem.Allocator, base: []const u8, overrides: []const u8, layer: []const u8) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var dst = try json_text.parseValue(a, base);
    const src = try json_text.parseValue(a, overrides);
    if (dst != .object or src != .object) return error.ConfigOverridesMustBeObject;
    if (src.object.contains("qwen4_norm_convention")) {
        log.err("[qwen4] qwen4_norm_convention cannot be set through {s}; remove that override and use a checkpoint-local config.json marker.\n", .{layer});
        return error.GlobalQwen4NormOverride;
    }
    try mergeObjects(a, &dst.object, src.object);
    var out: std.Io.Writer.Allocating = .init(a);
    var jws: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
    try dst.jsonStringify(&jws);
    return allocator.dupe(u8, out.written());
}

fn mergeObjects(a: std.mem.Allocator, dst: *std.json.ObjectMap, src: std.json.ObjectMap) !void {
    var it = src.iterator();
    while (it.next()) |e| {
        if (dst.getPtr(e.key_ptr.*)) |p| {
            if (p.* == .object and e.value_ptr.* == .object) {
                // The handle is copied, so a rehash inside the recursion would
                // be lost — merge through the copy and store it back. `p` stays
                // valid: `dst` itself is not written during the recursion.
                var child = p.object;
                try mergeObjects(a, &child, e.value_ptr.object);
                p.* = .{ .object = child };
                continue;
            }
        }
        // Keys and values are arena-owned by the override document, which
        // outlives this merge.
        try dst.put(a, e.key_ptr.*, e.value_ptr.*);
    }
}

test "mergeConfigJson: sanitizes bare Infinity and NaN in base config" {
    const a = std.testing.allocator;
    const out = try mergeConfigJson(a, "{\"model_type\":\"nemotron_h\",\"time_step_limit\":[0.0,Infinity],\"x\":NaN}", "{\"max_position_embeddings\":4096}", "test");
    defer a.free(out);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out, .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, 4096), parsed.value.object.get("max_position_embeddings").?.integer);
    try std.testing.expectEqualStrings("Infinity", parsed.value.object.get("time_step_limit").?.array.items[1].string);
    try std.testing.expectEqualStrings("NaN", parsed.value.object.get("x").?.string);
}
