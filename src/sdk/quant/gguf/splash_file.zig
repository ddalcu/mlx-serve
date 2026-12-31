//! What Splash refuses in a GGUF that `gguf.File` opens: it maps one file, never a split set, and its header rules are
//! narrower. Only the Splash route asks.

const std = @import("std");
const gguf = @import("gguf.zig");
const files = @import("files.zig");

pub const Error = error{ SplitGguf, UnsupportedGgufHeader };

/// `f`, opened from `path`, is one whole file Splash's reader takes, whatever links lead to it.
pub fn check(io: std.Io, allocator: std.mem.Allocator, path: []const u8, f: *const gguf.File) !void {
    const real = try std.Io.Dir.cwd().realPathFileAlloc(io, path, allocator);
    defer allocator.free(real);
    for ([_][]const u8{ path, real }) |p| if (files.isShardBasename(std.fs.path.basename(p))) return error.SplitGguf;
    try checkHeader(f);
}

fn checkHeader(f: *const gguf.File) Error!void {
    if (f.shards.len > 0) return error.SplitGguf;
    const tensors: i64 = @intCast(f.tensors.count());
    for ([_]struct { []const u8, i64 }{ .{ "split.count", 1 }, .{ "split.no", 0 }, .{ "split.tensors.count", tensors } }) |want|
        if (f.kv.get(want[0])) |v| if (v.asInt() != want[1]) return error.SplitGguf;

    if (f.version != 3 or f.tensors.count() > 16384 or f.kv.count() > 16384) return error.UnsupportedGgufHeader;
    // 32 stands for the absent key alone, never for a value that is no integer Splash reads.
    const alignment: i64 = if (f.kv.get("general.alignment")) |v| v.asInt() orelse return error.UnsupportedGgufHeader else 32;
    if (alignment < 8 or alignment > 65536 or !std.math.isPowerOfTwo(alignment)) return error.UnsupportedGgufHeader;
    const map = f.map orelse return;
    for (f.tensors.values()) |t| {
        if (t.n_dims == 0) return error.UnsupportedGgufHeader;
        for (t.dims[0..t.n_dims]) |d| if (d == 0) return error.UnsupportedGgufHeader;
        // The data section starts on the alignment, so a tensor's place in the file is as aligned as its offset. One of
        // an unknown type may lie outside the file (`gguf.File.parse`).
        const at = std.math.sub(usize, @intFromPtr(t.data.ptr), @intFromPtr(map.ptr)) catch return error.UnsupportedGgufHeader;
        if (at > map.len or at % @as(usize, @intCast(alignment)) != 0) return error.UnsupportedGgufHeader;
    }
}

// ── tests ──

const testing = std.testing;
const engine_pick = @import("engine_pick.zig");

/// `header` and `data` bytes behind it, as `name` in `dir`; its path, which the caller frees.
fn plant(dir: std.Io.Dir, name: []const u8, kvs: []const engine_pick.KV, tensors: []const engine_pick.TensorInfo) ![]u8 {
    const a = testing.allocator;
    const header = try engine_pick.buildHeaderWithTensors(a, kvs, tensors);
    defer a.free(header);
    const file = try std.mem.concat(a, u8, &.{ header, &@as([1024]u8, @splat(0)) });
    defer a.free(file);
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = file });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    return std.fs.path.join(a, &.{ buf[0..try dir.realPath(testing.io, &buf)], name });
}

fn verdict(path: []const u8) !void {
    var f = try gguf.File.open(testing.allocator, path);
    defer f.deinit();
    try check(testing.io, testing.allocator, path, &f);
}

test "check: one whole file, by its name, the name behind a link and what its header says of a split" {
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const one = [_]engine_pick.TensorInfo{.{ .name = "a", .ggml_type = 0, .dims = &.{8}, .offset = 0 }};
    const Case = struct { name: []const u8, kvs: []const engine_pick.KV = &.{}, want: ?anyerror = error.SplitGguf };
    for ([_]Case{
        .{ .name = "whole.gguf", .want = null },
        .{ .name = "m-00001-of-00001.gguf", .want = null },
        .{ .name = "stated.gguf", .want = null, .kvs = &.{ .{ .key = "split.count", .value = .{ .u32_v = 1 } }, .{ .key = "split.no", .value = .{ .u32_v = 0 } }, .{ .key = "split.tensors.count", .value = .{ .u32_v = 1 } } } },
        // A part that says nothing of its set is told by its name, whichever part it is.
        .{ .name = "m-00001-of-00002.gguf" },
        .{ .name = "m-00002-of-00002.gguf" },
        .{ .name = "none.gguf", .kvs = &.{.{ .key = "split.count", .value = .{ .u32_v = 0 } }} },
        .{ .name = "later.gguf", .kvs = &.{.{ .key = "split.no", .value = .{ .u32_v = 1 } }} },
        .{ .name = "short.gguf", .kvs = &.{.{ .key = "split.tensors.count", .value = .{ .u32_v = 2 } }} },
        .{ .name = "text.gguf", .kvs = &.{.{ .key = "split.no", .value = .{ .str = "0" } }} },
        // Refused before this rule: a renamed first part, a missing sibling.
        .{ .name = "renamed.gguf", .kvs = &.{.{ .key = "split.count", .value = .{ .u32_v = 2 } }}, .want = error.BadSplit },
        .{ .name = "alone-00001-of-00002.gguf", .kvs = &.{.{ .key = "split.count", .value = .{ .u32_v = 2 } }}, .want = error.FileNotFound },
    }) |c| {
        const path = try plant(tmp.dir, c.name, c.kvs, &one);
        defer a.free(path);
        errdefer std.debug.print("{s}\n", .{c.name});
        if (c.want) |e| try testing.expectError(e, verdict(path)) else try verdict(path);
    }
    // A complete set, whose tensors `gguf.File` joins.
    const count: engine_pick.KV = .{ .key = "split.count", .value = .{ .u32_v = 2 } };
    const first = try plant(tmp.dir, "set-00001-of-00002.gguf", &.{count}, &one);
    defer a.free(first);
    const second = try plant(tmp.dir, "set-00002-of-00002.gguf", &.{count}, &.{.{ .name = "b", .ggml_type = 0, .dims = &.{8}, .offset = 0 }});
    defer a.free(second);
    try testing.expectError(error.SplitGguf, verdict(first));
    // A link with a plain name to a part.
    try tmp.dir.symLink(io, "m-00002-of-00002.gguf", "plain.gguf", .{});
    const plain = try std.fs.path.join(a, &.{ std.fs.path.dirname(first).?, "plain.gguf" });
    defer a.free(plain);
    try testing.expectError(error.SplitGguf, verdict(plain));
}

test "check: the alignment is a power of two from 8 to 65536, and every tensor lies on it with no empty dimension" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const T = engine_pick.TensorInfo;
    for ([_]struct { alignment: ?u32, tensor: T, ok: bool }{
        .{ .alignment = null, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{8}, .offset = 32 }, .ok = true },
        .{ .alignment = 8, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{8}, .offset = 8 }, .ok = true },
        .{ .alignment = 256, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{8}, .offset = 256 }, .ok = true },
        .{ .alignment = 3, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{8}, .offset = 0 }, .ok = false },
        .{ .alignment = 4, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{8}, .offset = 0 }, .ok = false },
        .{ .alignment = 48, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{8}, .offset = 0 }, .ok = false },
        .{ .alignment = null, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{8}, .offset = 4 }, .ok = false },
        .{ .alignment = 64, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{8}, .offset = 32 }, .ok = false },
        // PQ2_0, which the reader keeps in the directory: its place counts too.
        .{ .alignment = null, .tensor = .{ .name = "a", .ggml_type = 142, .dims = &.{256}, .offset = 4 }, .ok = false },
        .{ .alignment = null, .tensor = .{ .name = "a", .ggml_type = 142, .dims = &.{256}, .offset = 1 << 40 }, .ok = false },
        .{ .alignment = null, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{ 8, 0 }, .offset = 0 }, .ok = false },
        .{ .alignment = null, .tensor = .{ .name = "a", .ggml_type = 0, .dims = &.{}, .offset = 0 }, .ok = false },
    }, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const kvs = [_]engine_pick.KV{.{ .key = "general.alignment", .value = .{ .u32_v = c.alignment orelse 0 } }};
        const path = try plant(tmp.dir, "m.gguf", if (c.alignment == null) &.{} else &kvs, &.{c.tensor});
        defer a.free(path);
        if (c.ok) try verdict(path) else try testing.expectError(error.UnsupportedGgufHeader, verdict(path));
    }
    // A header no model has: more keys than Splash reads.
    var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(a), .version = 3 };
    defer f.deinit();
    for ([_]gguf.Value{ .{ .bool = true }, .{ .uint = 1 << 63 }, .{ .uint = std.math.maxInt(u64) }, .{ .int = -32 }, .{ .float = 32 }, .{ .string = "32" } }) |v| {
        try f.kv.put(f.arena.allocator(), "general.alignment", v);
        try testing.expectError(error.UnsupportedGgufHeader, checkHeader(&f));
    }
    _ = f.kv.remove("general.alignment");
    try checkHeader(&f);
    for (0..16385) |i| try f.kv.put(f.arena.allocator(), try std.fmt.allocPrint(f.arena.allocator(), "k{d}", .{i}), .{ .uint = i });
    try testing.expectError(error.UnsupportedGgufHeader, checkHeader(&f));
}
