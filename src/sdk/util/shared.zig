//! Process-wide state with one storage per process, the server's. A `-Dunits` object (`src/unit.zig`) and an outside
//! plugin dylib (the kit's root) each compile their own copy of whatever code they reach, globals included, so state
//! the host sets or reads (CLI choices, memory accounting, the cluster, the MLX error latch, the log sink) would split
//! into one copy per image. `Shared` keeps the storage in the server, which exports it by an address function per cell,
//! and every other image binds to that function by name when it loads. Outside such an image it is a plain global.
//! A cell names the file that declares it (`@This()`): an image that binds takes a cell only from the server's own file
//! for it, so a plugin's copy of that file cannot bind its state to the server's by reusing the name and the layout.
//! `scripts/unit_globals.py` fails on a duplicated global that is neither shared nor listed as safe to duplicate.

const std = @import("std");
const cells = @import("shared_cells.zig");

/// True when compiled into an image that binds to the server's cells: its root declares `mlx_serve_unit` (a `-Dunits`
/// object, or a dylib the plugin kit builds).
pub const in_unit = @hasDecl(@import("root"), "mlx_serve_unit");

/// `owner`: the declaring file's `@This()`.
pub fn Shared(comptime T: type, comptime name: []const u8, comptime init: T, comptime owner: type) type {
    return struct {
        var storage: T = init;
        var cached: ?*T = null;
        const sym = symbol("mlx_serve_shared_", name, T, owner);
        pub const cell_name = name;
        pub const cell_owner = owner;

        pub fn addr() callconv(.c) *anyopaque {
            return @ptrCast(&storage);
        }

        comptime {
            if (!in_unit) @export(&addr, .{ .name = sym });
        }

        pub inline fn get() *T {
            if (!in_unit) return &storage;
            if (cached) |p| return p;
            const f = @extern(*const fn () callconv(.c) *anyopaque, .{ .name = sym });
            const p: *T = @ptrCast(@alignCast(f()));
            cached = p;
            return p;
        }
    };
}

/// A `threadlocal` the server and every other image share: the server holds the storage, and another image takes the
/// CURRENT thread's slot from it on every access (each thread's address differs, so nothing is cached).
pub fn SharedThreadLocal(comptime T: type, comptime name: []const u8, comptime init: T, comptime owner: type) type {
    return struct {
        threadlocal var storage: T = init;
        const sym = symbol("mlx_serve_shared_tls_", name, T, owner);
        pub const cell_name = name;
        pub const cell_owner = owner;

        pub fn addr() callconv(.c) *anyopaque {
            return @ptrCast(&storage);
        }

        comptime {
            if (!in_unit) @export(&addr, .{ .name = sym });
        }

        pub inline fn get() *T {
            if (!in_unit) return &storage;
            const f = @extern(*const fn () callconv(.c) *anyopaque, .{ .name = sym });
            return @ptrCast(@alignCast(f()));
        }
    };
}

/// A cell's symbol: its name and its layout as this image computes it, so an image whose `T` differs (another kit,
/// another optimize mode) fails to bind at load, by name, rather than reading the server's bytes as its own. An image
/// that binds takes only a server cell, declared in the server's file for it.
fn symbol(comptime prefix: []const u8, comptime name: []const u8, comptime T: type, comptime owner: type) [:0]const u8 {
    if (in_unit) {
        const file = cells.file(name) orelse @compileError("`Shared` \"" ++ name ++ "\" is not a server cell (sdk/util/shared_cells.zig): a plugin's own state is a plain `var`");
        if (comptime !std.mem.eql(u8, @typeName(owner), fileType(file)))
            @compileError("`Shared` \"" ++ name ++ "\" is declared in " ++ @typeName(owner) ++ ", not in the server's " ++ file ++ " (sdk/util/shared_cells.zig): a plugin's own state is a plain `var`");
    }
    return std.fmt.comptimePrint("{s}{s}_{x:0>8}", .{ prefix, name, layoutHash(T) });
}

/// The type name `@This()` has in `file` (a path under `src/`) in this image's copy of the server's files: the module's
/// prefix (this file's type name less `sdk.util.shared`) and the path with `.` for `/`, less `.zig`.
pub fn fileType(comptime file: []const u8) []const u8 {
    const own = @typeName(@This());
    comptime var name: []const u8 = own[0 .. own.len - "sdk.util.shared".len];
    inline for (file[0 .. file.len - ".zig".len]) |c| name = name ++ &[_]u8{if (c == '/') '.' else c};
    const done = name;
    return done;
}

fn layoutHash(comptime T: type) u32 {
    @setEvalBranchQuota(1_000_000);
    return comptime std.hash.Fnv1a_32.hash(layout(T));
}

/// Size, alignment and every field's offset, through the structs, optionals, arrays and unions stored in place.
fn layout(comptime T: type) []const u8 {
    comptime var s: []const u8 = std.fmt.comptimePrint("{d}/{d}", .{ @sizeOf(T), @alignOf(T) });
    switch (@typeInfo(T)) {
        .@"struct" => |st| inline for (st.field_names, st.field_types, st.field_attrs) |n, F, a| {
            if (!a.@"comptime") s = s ++ std.fmt.comptimePrint("({d}:", .{@offsetOf(T, n)}) ++ layout(F) ++ ")";
        },
        .@"union" => |u| inline for (u.field_types) |F| {
            s = s ++ "|" ++ layout(F);
        },
        .optional => |o| s = s ++ "?" ++ layout(o.child),
        .array => |a| s = s ++ "[" ++ layout(a.child),
        else => {},
    }
    return s;
}

test "SharedThreadLocal: each thread starts at init and keeps its own value" {
    const S = SharedThreadLocal(u32, "test_shared_tls", 3, @This());
    S.get().* = 9;
    var other: u32 = 0;
    const t = try std.Thread.spawn(.{}, struct {
        fn run(out: *u32) void {
            out.* = S.get().*;
        }
    }.run, .{&other});
    t.join();
    try std.testing.expectEqual(@as(u32, 3), other);
    try std.testing.expectEqual(@as(u32, 9), S.get().*);
}

test "Shared: outside a unit the storage is the module's own and starts at init" {
    const S = Shared(u32, "test_shared_counter", 7, @This());
    try std.testing.expectEqual(@as(u32, 7), S.get().*);
    S.get().* += 1;
    try std.testing.expectEqual(@as(u32, 8), S.get().*);
}

test "Shared: a cell's symbol follows its layout: size, alignment and field offsets" {
    const A = struct { a: u32, b: u64 };
    try std.testing.expectEqual(layoutHash(A), layoutHash(struct { x: u32, y: u64 }));
    try std.testing.expect(layoutHash(A) != layoutHash(struct { a: u64, b: u64 }));
    try std.testing.expect(layoutHash(A) != layoutHash(?A));
    try std.testing.expect(layoutHash(struct { a: A }) != layoutHash(struct { a: extern struct { a: u64, b: u32 } }));
}

test "Shared: a cell's declaring file is the type name its `@This()` has" {
    try std.testing.expectEqualStrings(@typeName(@import("err_name.zig")), fileType("sdk/util/err_name.zig"));
    try std.testing.expectEqualStrings(@typeName(@This()), fileType("sdk/util/shared.zig"));
}

// Bar: a `Shared` whose type is itself a pointer (a load's opened state, null until one opens) compiles and keeps
// what is stored, as `SharedThreadLocal` already does.
test "Shared: a pointer type's storage compiles and keeps what is stored" {
    var x: u32 = 5;
    const S = Shared(?*u32, "test_shared_pointer", null, @This());
    try std.testing.expect(S.get().* == null);
    S.get().* = &x;
    try std.testing.expectEqual(@as(u32, 5), S.get().*.?.*);
    S.get().* = null;
}
