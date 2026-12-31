//! An in-memory `gguf.File` (an arch's `testFile`) as a file every header reader opens: its metadata and tensor
//! directory, then a hole of zeros the size of its largest tensor, where all of them point.

const std = @import("std");
const gguf = @import("../quant/gguf/gguf.zig");

pub fn write(io: std.Io, a: std.mem.Allocator, dir: std.Io.Dir, name: []const u8, f: *const gguf.File) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "GGUF");
    try num(a, &out, @as(u32, f.version));
    try num(a, &out, @as(u64, f.tensors.count()));
    try num(a, &out, @as(u64, f.kv.count()));
    var it = f.kv.iterator();
    while (it.next()) |kv| {
        try str(a, &out, kv.key_ptr.*);
        // The type ids of `gguf.ValueType`.
        switch (kv.value_ptr.*) {
            .uint => |v| if (v > std.math.maxInt(u32)) {
                try num(a, &out, @as(u32, 10));
                try num(a, &out, v);
            } else {
                try num(a, &out, @as(u32, 4));
                try num(a, &out, @as(u32, @intCast(v)));
            },
            .float => |v| {
                try num(a, &out, @as(u32, 6));
                try num(a, &out, @as(f32, @floatCast(v)));
            },
            .bool => |v| {
                try num(a, &out, @as(u32, 7));
                try out.append(a, @intFromBool(v));
            },
            .string => |v| {
                try num(a, &out, @as(u32, 8));
                try str(a, &out, v);
            },
            .array => |v| {
                try num(a, &out, @as(u32, 9));
                try num(a, &out, @as(u32, @backingInt(v.elem_type)));
                try num(a, &out, @as(u64, v.len));
                try out.appendSlice(a, v.bytes);
            },
            .int => return error.Unsupported,
        }
    }
    var largest: u64 = 0;
    for (f.tensors.keys(), f.tensors.values()) |key, t| {
        try str(a, &out, key);
        try num(a, &out, t.n_dims);
        for (t.dims[0..t.n_dims]) |d| try num(a, &out, d);
        try num(a, &out, @as(u32, @backingInt(t.ty)));
        try num(a, &out, @as(u64, 0));
        if (t.ty.supported()) largest = @max(largest, t.elems() / t.ty.blockElems() * t.ty.blockBytes());
    }
    const file = try dir.createFile(io, name, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, out.items);
    try file.setLength(io, std.mem.alignForward(u64, out.items.len, 32) + largest);
}

/// `f` as the complete set `<stem>-00001-of-00002.gguf` and its second part, its tensors shared out between them.
pub fn writeSplit(io: std.Io, a: std.mem.Allocator, dir: std.Io.Dir, stem: []const u8, f: *const gguf.File) !void {
    for (0..2) |no| {
        var part = gguf.File{ .arena = std.heap.ArenaAllocator.init(a), .version = f.version };
        defer part.deinit();
        const pa = part.arena.allocator();
        if (no == 0) part.kv = try f.kv.clone(pa);
        try part.kv.put(pa, "split.no", .{ .uint = no });
        try part.kv.put(pa, "split.count", .{ .uint = 2 });
        try part.kv.put(pa, "split.tensors.count", .{ .uint = f.tensors.count() });
        for (f.tensors.keys(), f.tensors.values(), 0..) |name, t, i| if (i % 2 == no) try part.tensors.put(pa, name, t);
        try write(io, a, dir, try std.fmt.allocPrint(pa, "{s}-{d:0>5}-of-00002.gguf", .{ stem, no + 1 }), &part);
    }
}

fn num(a: std.mem.Allocator, out: *std.ArrayList(u8), v: anytype) !void {
    try out.appendSlice(a, std.mem.asBytes(&v));
}

fn str(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try num(a, out, @as(u64, s.len));
    try out.appendSlice(a, s);
}
