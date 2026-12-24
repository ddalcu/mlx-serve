//! A GLP vector as a GGUF v3 file, for the tests of what reads one (`sdk/weights/glp.zig`, the saved-vector arm).
const std = @import("std");

pub const Value = union(enum) { str: []const u8, uint: u32, float: f32, boolean: bool };
pub const Kv = struct { key: []const u8, value: Value };
/// A tensor directory entry: 1-D of `data` unless `dims` says otherwise.
pub const Dir = struct { name: []const u8, data: []const f32, ty: u32 = 0, dims: []const u64 = &.{} };

fn putString(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, s.len, .little);
    try out.appendSlice(a, &len);
    try out.appendSlice(a, s);
}

/// A GGUF file: `kvs`, then one F32 tensor per `Dir`, 1-D unless `dims` says otherwise.
pub fn bytes(a: std.mem.Allocator, kvs: []const Kv, dirs: []const Dir, version: u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "GGUF");
    var b: [8]u8 = undefined;
    std.mem.writeInt(u32, b[0..4], version, .little);
    try out.appendSlice(a, b[0..4]);
    for ([_]u64{ dirs.len, kvs.len }) |n| {
        std.mem.writeInt(u64, &b, n, .little);
        try out.appendSlice(a, &b);
    }
    for (kvs) |kv| {
        try putString(a, &out, kv.key);
        var head: [8]u8 = undefined;
        switch (kv.value) {
            .str => |s| {
                std.mem.writeInt(u32, head[0..4], 8, .little);
                try out.appendSlice(a, head[0..4]);
                try putString(a, &out, s);
            },
            .uint => |v| {
                std.mem.writeInt(u32, head[0..4], 4, .little);
                std.mem.writeInt(u32, head[4..8], v, .little);
                try out.appendSlice(a, &head);
            },
            .float => |v| {
                std.mem.writeInt(u32, head[0..4], 6, .little);
                std.mem.writeInt(u32, head[4..8], @bitCast(v), .little);
                try out.appendSlice(a, &head);
            },
            .boolean => |v| {
                std.mem.writeInt(u32, head[0..4], 7, .little);
                try out.appendSlice(a, head[0..4]);
                try out.append(a, if (v) 1 else 0);
            },
        }
    }
    var offset: u64 = 0;
    for (dirs) |d| {
        const dims: []const u64 = if (d.dims.len > 0) d.dims else &.{d.data.len};
        try putString(a, &out, d.name);
        std.mem.writeInt(u32, b[0..4], @intCast(dims.len), .little);
        try out.appendSlice(a, b[0..4]);
        for (dims) |n| {
            std.mem.writeInt(u64, &b, n, .little);
            try out.appendSlice(a, &b);
        }
        std.mem.writeInt(u32, b[0..4], d.ty, .little);
        try out.appendSlice(a, b[0..4]);
        std.mem.writeInt(u64, &b, offset, .little);
        try out.appendSlice(a, &b);
        offset += d.data.len * 4;
    }
    while (out.items.len % 32 != 0) try out.append(a, 0);
    for (dirs) |d| for (d.data) |x| {
        var e: [4]u8 = undefined;
        std.mem.writeInt(u32, &e, @bitCast(x), .little);
        try out.appendSlice(a, &e);
    };
    return out.toOwnedSlice(a);
}

/// `glp.content_sha256` as the writer leaves it: the direction tensors' bytes in layer order.
pub fn contentHash(dirs: []const Dir) ![64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (dirs) |d| for (d.data) |x| {
        var e: [4]u8 = undefined;
        std.mem.writeInt(u32, &e, @bitCast(x), .little);
        h.update(&e);
    };
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

/// One rank-1 projective vector at `residual_stream_post_layer`: a unit direction `width` wide for each of
/// `layers`, every gate the reader names met.
pub fn vector(a: std.mem.Allocator, name: []const u8, layers: []const u32, width: usize, alpha_default: f32) ![]u8 {
    const dirs = try a.alloc(Dir, layers.len);
    defer a.free(dirs);
    const rows = try a.alloc(f32, layers.len * width);
    defer a.free(rows);
    var state: u64 = 0x9e37_79b9_7f4a_7c15;
    for (dirs, layers, 0..) |*d, layer, i| {
        const row = rows[i * width ..][0..width];
        var norm: f64 = 0;
        for (row) |*x| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            x.* = @floatFromInt(@as(i32, @intCast((state >> 33) % 4001)) - 2000);
            norm += @as(f64, x.*) * x.*;
        }
        for (row) |*x| x.* = @floatCast(x.* / @sqrt(norm));
        d.* = .{ .name = try std.fmt.allocPrint(a, "direction.{d}", .{layer}), .data = row };
    }
    defer for (dirs) |d| a.free(d.name);
    var listed: std.ArrayList(u8) = .empty;
    defer listed.deinit(a);
    for (layers, 0..) |layer, i| {
        if (i > 0) try listed.append(a, ',');
        try listed.print(a, "{d}", .{layer});
    }
    const kvs = [_]Kv{
        .{ .key = "general.architecture", .value = .{ .str = "controlvector" } },
        .{ .key = "general.name", .value = .{ .str = name } },
        .{ .key = "glp.spec_version", .value = .{ .uint = 1 } },
        .{ .key = "glp.mode", .value = .{ .str = "project" } },
        .{ .key = "glp.alpha_default", .value = .{ .float = alpha_default } },
        .{ .key = "glp.rank", .value = .{ .uint = 1 } },
        .{ .key = "glp.hook_point", .value = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.layer_ids_zero_based", .value = .{ .str = listed.items } },
        .{ .key = "glp.content_sha256", .value = .{ .str = &try contentHash(dirs) } },
    };
    return bytes(a, &kvs, dirs, 3);
}

