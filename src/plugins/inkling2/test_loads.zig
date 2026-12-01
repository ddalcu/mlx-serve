//! The packs the inkling2 tests load whole (the release, its DFlash2 pair, a pack), held for the test binary: the first
//! test that asks for a load (`hold`) opens it, and a later test that asks for the same load takes the one held. One load
//! is held at a time: an ask for another frees the held one first, and so does a test that opens its own (`drop`).
//! A load's key is its type, the asking test's parts (the pack's directory, its trunk) and every registered Inkling 2
//! variable as it reads at the ask, so no load made under one value of a variable serves a test that asks under another.
//! A held load lives on the C allocator, never `std.testing.allocator` (whose leak check runs after each test), until
//! the next ask for another load, a `drop`, or the process's exit.

const std = @import("std");
const env = @import("../../env.zig");

const gpa = std.heap.c_allocator;

const Held = struct {
    key: []u8,
    arena: *std.heap.ArenaAllocator,
    ptr: *anyopaque,
    close: *const fn (*anyopaque) void,
};

var held: ?Held = null;

/// The held `T` for `parts`: the one held when its key matches, else one opened in place of the held load by
/// `opener.open(t, arena)` (`t` the `T` to fill, `arena` an allocator that lives as long as the load). `T` has
/// `close(*T) void`, which `drop` calls.
pub fn hold(comptime T: type, parts: []const []const u8, opener: anytype) !*T {
    var key: std.ArrayList(u8) = .empty;
    defer key.deinit(gpa);
    try keyOf(&key, @typeName(T), parts);
    if (held) |h| if (std.mem.eql(u8, h.key, key.items)) {
        const t: *T = @ptrCast(@alignCast(h.ptr));
        return t;
    };
    drop();
    const own_key = try gpa.dupe(u8, key.items);
    errdefer gpa.free(own_key);
    const arena = try gpa.create(std.heap.ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const t = try gpa.create(T);
    errdefer gpa.destroy(t);
    try opener.open(t, arena.allocator());
    held = .{ .key = own_key, .arena = arena, .ptr = t, .close = closeAs(T) };
    return t;
}

/// Frees the held load, if any. A test that opens a load of its own calls it first, so one load is resident at a time.
pub fn drop() void {
    const h = held orelse return;
    held = null;
    h.close(h.ptr);
    h.arena.deinit();
    gpa.destroy(h.arena);
    gpa.free(h.key);
}

fn closeAs(comptime T: type) *const fn (*anyopaque) void {
    return &struct {
        fn close(p: *anyopaque) void {
            const t: *T = @ptrCast(@alignCast(p));
            t.close();
            gpa.destroy(t);
        }
    }.close;
}

/// `kind`, then each of `parts`, then each registered variable whose name holds `INKLING2` with its value now (or none
/// when unset), NUL-separated.
fn keyOf(key: *std.ArrayList(u8), kind: []const u8, parts: []const []const u8) !void {
    @setEvalBranchQuota(100_000);
    try key.appendSlice(gpa, kind);
    for (parts) |p| {
        try key.append(gpa, 0);
        try key.appendSlice(gpa, p);
    }
    inline for (comptime @typeInfo(env.vars).@"struct".decls) |d| {
        const n = d.name;
        if (comptime std.mem.indexOf(u8, n, "INKLING2") != null) {
            try key.append(gpa, 0);
            try key.appendSlice(gpa, n);
            if (env.named(n)) |v| {
                try key.append(gpa, '=');
                try key.appendSlice(gpa, std.mem.span(v));
            }
        }
    }
}
