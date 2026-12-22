//! Store rotated keys unless the history can change temporal slot.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const h3 = @import("h3.zig");
const plan = @import("realita_plan.zig");
const Key = plan.Key;
const Pair = [2]mlx.mlx_array;

const slots = plan.max_prefix + 1;

/// The generated dialogue and driving waveform change each turn. Neither enters the portrait prefill.
pub fn conditionKey(image: []const u8, voice: []const u8, prompt: []const u8, seed: u64, width: u32, height: u32, ref_w: u32, ref_h: u32) [32]u8 {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update(std.mem.asBytes(&seed));
    hash.update(std.mem.asBytes(&[4]u32{ width, height, ref_w, ref_h }));
    for ([_][]const u8{ image, voice, prompt }) |bytes| {
        hash.update(std.mem.asBytes(&bytes.len));
        hash.update(bytes);
    }
    return hash.finalResult();
}

pub const Cache = struct {
    allocator: std.mem.Allocator,
    layers: [][slots]Pair,
    rotated: []mlx.mlx_array,
    rolling: bool = false,
    keys: [slots]?Key = @splat(null),
    prefix: [plan.max_prefix]usize = undefined,
    count: usize = 0,
    write: ?usize = null,

    pub fn init(a: std.mem.Allocator, layers: usize) !Cache {
        const buf = try a.alloc([slots]Pair, layers);
        errdefer a.free(buf);
        @memset(buf, @splat(@splat(.{})));
        const rotated = try a.alloc(mlx.mlx_array, layers);
        @memset(rotated, .{});
        return .{ .allocator = a, .layers = buf, .rotated = rotated };
    }

    pub fn deinit(self: *Cache) void {
        self.clearRotation();
        self.allocator.free(self.rotated);
        for (0..slots) |i| self.release(i);
        self.allocator.free(self.layers);
    }

    pub fn clearHistory(self: *Cache) void {
        self.count = 0;
        self.write = null;
        for (self.keys, 0..) |entry, i| {
            const k = entry orelse continue;
            if (k.kind == .chunk or k.kind == .audio_chunk) self.release(i);
            if (k.kind == .prompt) self.keys[i].?.index = 0;
        }
    }

    fn release(self: *Cache, slot: usize) void {
        if (self.keys[slot] == null) return;
        for (self.layers) |*layer| {
            for (&layer[slot]) |*arr| {
                if (arr.ctx != null) _ = mlx.mlx_array_free(arr.*);
                arr.* = .{};
            }
        }
        self.keys[slot] = null;
    }

    fn find(self: *Cache, key: ?Key) ?usize {
        for (self.keys, 0..) |entry, i| if (std.meta.eql(entry, key)) return i;
        return null;
    }

    pub fn prepare(self: *Cache, key: ?Key, prefix: []const Key) !void {
        if (prefix.len > self.prefix.len) return error.InvalidCachePrefix;
        self.write = null;
        self.count = prefix.len;
        for (prefix, 0..) |entry, i| {
            if (key) |k| {
                if (std.meta.eql(k, entry) or (k.kind == .prompt and entry.kind == .prompt))
                    return error.InvalidCachePrefix;
            }
            const slot = self.find(entry) orelse return error.MissingCacheEntry;
            if (std.mem.indexOfScalar(usize, self.prefix[0..i], slot) != null) return error.InvalidCachePrefix;
            self.prefix[i] = slot;
        }
        const k = key orelse return;
        if (k.kind == .prompt) {
            for (self.keys, 0..) |entry, i| if (entry != null and entry.?.kind == .prompt) self.release(i);
        }
        if (self.find(k) != null) return error.DuplicateCacheEntry;
        const slot = self.find(null) orelse return error.CacheFull;
        self.keys[slot] = k;
        self.write = slot;
    }

    pub fn clearRotation(self: *Cache) void {
        for (self.rotated) |*arr| {
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr.*);
            arr.* = .{};
        }
    }

    // Both passes see the same media history. Rotate its original keys just once,
    // leaving the portrait, text and voice at their permanent positions.
    pub fn rotateHistory(self: *Cache, table: h3.RopeTables, s: mlx.mlx_stream) !void {
        for (self.layers, self.rotated) |*row, *rotated| {
            var parts: [plan.max_prefix]mlx.mlx_array = undefined;
            var n: usize = 0;
            for (self.prefix[0..self.count]) |slot| {
                const kind = self.keys[slot].?.kind;
                if (kind != .chunk and kind != .audio_chunk) continue;
                if (row[slot][0].ctx == null) return error.MissingCacheEntry;
                parts[n] = row[slot][0];
                n += 1;
            }
            const raw = try h3.concat(parts[0..n], 2, s);
            defer _ = mlx.mlx_array_free(raw);
            rotated.* = try h3.rotateStreaming(raw, table, s);
        }
    }

    /// Caller owns the returned handles. Null prepare key leaves no noisy KV in the cache.
    pub fn join(self: *Cache, layer: usize, k: mlx.mlx_array, v: mlx.mlx_array, raw_key: ?mlx.mlx_array, s: mlx.mlx_stream) !Pair {
        const row = &self.layers[layer];
        var result: Pair = @splat(.{});
        errdefer for (result) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
        };
        for (Pair{ k, v }, 0..) |current, channel| {
            if (self.write) |slot| try mlx.check(mlx.mlx_array_set(&row[slot][channel], if (channel == 0) raw_key orelse k else v));
            if (self.count == 0) {
                try mlx.check(mlx.mlx_array_set(&result[channel], current));
                continue;
            }
            var parts: [slots]mlx.mlx_array = undefined;
            var n: usize = 0;
            for (self.prefix[0..self.count]) |slot| {
                const kind = self.keys[slot].?.kind;
                if (channel == 0 and self.rotated[layer].ctx != null and (kind == .chunk or kind == .audio_chunk)) {
                    parts[n] = self.rotated[layer];
                    n += 1;
                    break;
                }
                parts[n] = row[slot][channel];
                if (parts[n].ctx == null) return error.MissingCacheEntry;
                n += 1;
            }
            parts[n] = current;
            result[channel] = try h3.concat(parts[0 .. n + 1], 2, s);
        }
        return result;
    }

    /// A clean pass only needs K/V. Evaluating the last pair runs all prior
    /// blocks and prunes the final attention, MLP and output heads.
    pub fn written(self: *const Cache) !Pair {
        const slot = self.write orelse return error.MissingCacheEntry;
        if (self.layers.len == 0) return error.MissingCacheEntry;
        const pair = self.layers[self.layers.len - 1][slot];
        for (pair) |arr| if (arr.ctx == null) return error.MissingCacheEntry;
        return pair;
    }

    pub fn evalWritten(self: *const Cache) !void {
        try @import("../../mlx/ops.zig").evalMany(&try self.written());
    }

    pub fn finish(self: *Cache, p: plan.Plan, i: u32, s: mlx.mlx_stream) !void {
        for (self.keys, 0..) |entry, slot| {
            const key = entry orelse continue;
            if (key.kind != .chunk and key.kind != .audio_chunk) continue;
            const keep = p.retain(key.index, i + 1) orelse {
                self.release(slot);
                continue;
            };
            if (keep == key.kind) continue;
            std.debug.assert(keep == .audio_chunk);
            const chunk = p.chunk(key.index);
            const rows: c_int = @intCast((chunk.audio_end - chunk.audio_start) * 2);
            for (self.layers) |*layer| {
                for (&layer[slot]) |*arr| {
                    if (arr.ctx == null) return error.MissingCacheEntry;
                    const tail = try h3.sliceAxisTail(arr.*, 2, rows, s);
                    defer _ = mlx.mlx_array_free(tail);
                    var compact = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_contiguous(&compact, tail, false, s));
                    _ = mlx.mlx_array_free(arr.*);
                    arr.* = compact;
                }
            }
            self.keys[slot] = .{ .kind = keep, .index = key.index };
        }
    }
};

test "minimax h3 realita cache joins in prefix order and retains stereo audio only" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var cache = try Cache.init(std.testing.allocator, 2);
    defer cache.deinit();
    const p = plan.Plan{ .video_t = 102, .audio_t = 575 };
    const past = Key{ .kind = .chunk, .index = 1 };
    try std.testing.expectError(error.MissingCacheEntry, cache.prepare(null, &.{past}));
    try cache.prepare(past, &.{});
    try std.testing.expectError(error.MissingCacheEntry, cache.evalWritten());
    for (0..2) |layer| {
        var data: [2 * 61]f32 = undefined;
        for (&data, 0..) |*x, i| x.* = @floatFromInt(200 * layer + i);
        const a = mlx.mlx_array_new_data(&data, &.{ 1, 2, 61, 1 }, 4, .float32);
        defer _ = mlx.mlx_array_free(a);
        const joined = try cache.join(layer, a, a, null, s);
        for (joined) |arr| _ = mlx.mlx_array_free(arr);
    }
    try cache.evalWritten();
    for (cache.layers[1][cache.write.?]) |arr| try std.testing.expect(mlx.arrayIsAvailable(arr));
    try cache.finish(p, 2, s);
    const audio = Key{ .kind = .audio_chunk, .index = 1 };
    try cache.prepare(null, &.{audio});
    try std.testing.expectError(error.MissingCacheEntry, cache.evalWritten());
    const a = mlx.mlx_array_new_data(&[_]f32{ -1, -2 }, &.{ 1, 2, 1, 1 }, 4, .float32);
    defer _ = mlx.mlx_array_free(a);
    const joined = try cache.join(1, a, a, null, s);
    defer for (joined) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    for (joined) |arr| {
        try mlx.check(mlx.mlx_array_eval(arr));
        try std.testing.expectEqualSlices(c_int, &.{ 1, 2, 57, 1 }, mlx.getShape(arr));
        const data = mlx.mlx_array_data_float32(arr).?;
        try std.testing.expectEqual(205, data[0]);
        try std.testing.expectEqual(260, data[55]);
        try std.testing.expectEqual(-1, data[56]);
        try std.testing.expectEqual(266, data[57]);
        try std.testing.expectEqual(-2, data[113]);
    }
    try cache.finish(p, 7, s);
    try std.testing.expectError(error.MissingCacheEntry, cache.prepare(null, &.{audio}));
}

test "minimax h3 realita a new turn retains only complete conditions even after a partial chunk" {
    var cache = try Cache.init(std.testing.allocator, 1);
    defer cache.deinit();
    const prefix = [_]Key{ .{ .kind = .global }, .{ .kind = .reference }, .{ .kind = .prompt } };
    for (prefix, 0..) |key, i| try cache.prepare(key, prefix[0..i]);
    try cache.prepare(.{ .kind = .audio_chunk, .index = 1 }, &prefix);
    try cache.prepare(.{ .kind = .chunk, .index = 2 }, &prefix);
    try cache.prepare(.{ .kind = .prompt, .index = 1 }, prefix[0..2]);
    cache.clearHistory();
    try cache.prepare(null, &prefix);
    try std.testing.expectError(error.MissingCacheEntry, cache.prepare(null, &.{.{ .kind = .chunk, .index = 2 }}));
    try std.testing.expectError(error.MissingCacheEntry, cache.prepare(null, &.{.{ .kind = .audio_chunk, .index = 1 }}));
}

test "minimax h3 realita conditions are keyed by portrait, voice, prompt, canvas and augmentation" {
    const id = conditionKey("image", "voice", "hello", 7, 256, 256, 448, 448);
    inline for (.{
        conditionKey("image", "voice", "hello", 8, 256, 256, 448, 448),
        conditionKey("image", "voice", "hello", 7, 512, 256, 448, 448),
        conditionKey("image", "voice", "hello", 7, 256, 256, 256, 448),
        conditionKey("imagev", "oice", "hello", 7, 256, 256, 448, 448),
        conditionKey("image", "", "hello", 7, 256, 256, 448, 448),
        conditionKey("image", "voice", "other", 7, 256, 256, 448, 448),
    }) |other| try std.testing.expect(!std.mem.eql(u8, &id, &other));
}
