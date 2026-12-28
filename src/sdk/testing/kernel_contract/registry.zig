//! The kernel registry: every area's registrations and the planted controls. Gate 5 runs over all of them in
//! `zig build test` with no device; gates 1-4 run on the Metal device (`-Dtest-filter="kernel contract"`).
//! An area registers in a `contract.zig` beside its block code (see REGISTERING.md) and is listed in `areas`.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const spec = @import("spec.zig");
const gates = @import("gates.zig");
const limits = @import("limits.zig");
const metal = @import("metal.zig");
const shard = @import("../shard.zig");

const areas = .{
    @import("controls.zig"),
    @import("../../blocks/norms/contract.zig"),
    @import("../../blocks/rope/contract.zig"),
    @import("../../blocks/ssm/contract.zig"),
    @import("../../blocks/hc/contract.zig"),
    @import("../../blocks/gdn/contract.zig"),
    @import("../../blocks/kda/contract.zig"),
    @import("../../blocks/attention/contract.zig"),
    @import("../../blocks/qmm/contract.zig"),
    @import("../../../engines/mlx/sampling/contract.zig"),
    @import("../../../engines/mlx/spec/contract.zig"),
    @import("../../../plugins/gemma4/contract.zig"),
    @import("../../../plugins/qwen4_exp/contract.zig"),
    @import("../../blocks/attention/sparse_block/contract.zig"),
    @import("../../../plugins/minimax_h3/contract.zig"),
    @import("../../../plugins/ltx/contract.zig"),
    @import("../../../plugins/ming_tts/contract.zig"),
    @import("../../quant/gguf/contract.zig"),
    @import("../../blocks/mlp/contract.zig"),
    @import("../../quant/contract.zig"),
    @import("../../blocks/dit/contract.zig"),
    @import("../../blocks/linear/contract.zig"),
    @import("../../blocks/moe/contract.zig"),
    @import("../../../plugins/inkling2/moe_verify_nax/contract.zig"),
    @import("../../../plugins/inkling2/vsample/contract.zig"),
    @import("../../../plugins/deepseek_v4/contract.zig"),
    @import("../../../plugins/deepseek_v41/contract.zig"),
    @import("../../../plugins/idol/contract.zig"),
    @import("../../../plugins/inkling2/contract.zig"),
    @import("../../../plugins/inkling2/decode_nax/contract.zig"),
    @import("../../../plugins/acemusic/contract.zig"),
    @import("../../../plugins/acestep/contract.zig"),
    @import("../../blocks/vae/contract.zig"),
    @import("../../vision/contract.zig"),
    @import("../../../plugins/yue2/contract.zig"),
    @import("../../../plugins/trellis2/contract.zig"),
    @import("../../../plugins/nemochonk/contract.zig"),
    @import("../../../plugins/dory2/contract.zig"),
};

pub const Set = @import("set.zig").Set;

pub fn build(a: std.mem.Allocator) !Set {
    var set = Set.init(a);
    errdefer set.deinit();
    inline for (areas) |area| {
        const first = set.kernels.items.len;
        try area.register(&set);
        for (set.kernels.items[first..]) |*k| k.area = @typeName(area);
    }
    return set;
}

/// Gate 5 on `k`: its Metal launch at every shape of its spec (served and edges) on every Apple family, and each
/// shape's geometry against the launch, problems written to `out`; returns how many (0 for a kernel with no Metal launch).
pub fn gate5(a: std.mem.Allocator, k: gates.Kernel, out: *std.ArrayList(u8)) !usize {
    const launch = k.vt.launch orelse return 0;
    const geometry = k.vt.geometry orelse return 0;
    const l = launch(k.ctx);
    const list = try spec.shapes(a, k.spec);
    defer a.free(list);
    var n: usize = 0;
    var shapes: usize = 0;
    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(a);
    for (list) |shape| if (geometry(k.ctx, shape)) |g| {
        scratch.clearRetainingCapacity();
        const here = try limits.metalAll(&.{l.record(k.spec.name, shape, g.threads())}, &scratch, a) + try l.described(k.spec.name, g, &scratch, a);
        if (here == 0) continue;
        if (shapes == 0) try out.print(a, "{s}  (first at {d}x{d}x{d})\n", .{ scratch.items, shape.rows, shape.n, shape.k });
        shapes += 1;
        n += here;
    };
    if (shapes > 1) try out.print(a, "  {s}: {d} shapes in all\n", .{ k.spec.name, shapes });
    return n;
}

// ── tests ──

test "kernel contract gate 5: every registered launch fits every chip, every limits control is caught" {
    const a = std.testing.allocator;
    var set = try build(a);
    defer set.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var bad: usize = 0;
    var controls: usize = 0;
    for (set.kernels.items) |k| {
        const mark = out.items.len;
        // Offline M1/M2 capture evaluates the launch on the local GPU.
        if (k.spec.g16s) {
            const launch = k.vt.launch.?(k.ctx);
            try std.testing.expect(!launch.offline and launch.min_gen == 16);
        }
        const n = try gate5(a, k, &out);
        const known = if (k.spec.known) |kn| kn.gate == .limits else false;
        if (k.control == .limits) {
            controls += 1;
            if (n == 0) {
                std.debug.print("CONTROL MISSED {s}: gate 5 found no problem\n", .{k.spec.name});
                bad += 1;
            }
            out.shrinkRetainingCapacity(mark);
        } else if (known) {
            if (n == 0) {
                std.debug.print("FAIL limits {s}: passes now; drop its known finding\n", .{k.spec.name});
                bad += 1;
            } else std.debug.print("KNOWN limits {s}: {s}\n", .{ k.spec.name, k.spec.known.?.finding });
            out.shrinkRetainingCapacity(mark);
        } else bad += n;
    }
    if (out.items.len > 0) std.debug.print("{s}", .{out.items});
    try std.testing.expect(controls >= 2);
    try std.testing.expectEqual(@as(usize, 0), bad);
}

/// A dispatch of `outs` outputs of rank `rank` and `args` template args.
fn wide(comptime outs: usize, comptime args: usize, comptime rank: usize) fn (spec.Shape) metal.Geometry {
    return struct {
        fn f(_: spec.Shape) metal.Geometry {
            var g = metal.Geometry{ .grid = .{ 1, 1, 1 }, .tg = .{ 1, 1, 1 } };
            const dims: [rank]c_int = @splat(1);
            for (0..outs) |_| g.out(&dims, .float32);
            for (0..args) |_| g.int("N", 1);
            return g;
        }
    }.f;
}

test "kernel contract gate 5: a geometry past Metal's 31 buffers or unlike its launch is named, never written past" {
    const a = std.testing.allocator;
    const Row = @import("controls.zig").Row;
    const names: [32][*:0]const u8 = @splat("y");
    const one = struct {
        fn f(_: spec.Shape) usize {
            return 1;
        }
    }.f;
    const cases = [_]struct { name: []const u8, outs: usize, dispatch: *const fn (spec.Shape) metal.Geometry, bad: bool }{
        .{ .name = "29 outputs and 2 inputs", .outs = 29, .dispatch = wide(29, 0, 1), .bad = false },
        .{ .name = "30 outputs and 2 inputs", .outs = 30, .dispatch = wide(30, 0, 1), .bad = true },
        .{ .name = "a 32nd output", .outs = 32, .dispatch = wide(32, 0, 1), .bad = true },
        .{ .name = "a 21st template arg", .outs = 1, .dispatch = wide(1, 21, 1), .bad = true },
        .{ .name = "a 5-D output", .outs = 1, .dispatch = wide(1, 0, 5), .bad = true },
        .{ .name = "2 outputs where the launch registers 1", .outs = 1, .dispatch = wide(2, 0, 1), .bad = true },
    };
    inline for (cases) |c| {
        const l = metal.Launch{ .name = "wide", .inputs = &.{ "x", "w" }, .outputs = names[0..c.outs], .source = "", .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };
        var set = Set.init(a);
        defer set.deinit();
        const s = spec.Spec{ .name = c.name, .accum = .f32, .depth = one, .out = .f32, .tiles = .{ .{}, .{}, .{} }, .served = &.{.{ .rows = 1, .n = 1, .k = 1 }} };
        try set.add(Row, Row.init(a, &l, .sum, c.dispatch), s, null);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        const n = try gate5(a, set.kernels.items[0], &out);
        try std.testing.expectEqual(c.bad, n > 0);
        if (c.bad) try std.testing.expect(std.mem.indexOf(u8, out.items, c.name) != null);
    }
}

test "sharded: kernel contract gates 1-4: every registered kernel passes, every planted control goes red" {
    if (!builtin.os.tag.isDarwin() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = try build(a);
    defer set.deinit();
    // A sharded run (`MLX_SERVE_TEST_SHARD=k/n`) checks every n-th kernel from k.
    const sh = shard.current();
    var mine: std.ArrayList(gates.Kernel) = .empty;
    defer mine.deinit(a);
    for (set.kernels.items, 0..) |k, i| if (sh.owns(i)) try mine.append(a, k);
    var t: gates.Tally = .{};
    try gates.runAll(a, mine.items, 0xc0de, &t);
    if (t.cached != 0) std.debug.print("[test-cache] {d} cached kernels\n", .{t.cached});
    std.debug.print("SUMMARY kernel contract: {d}/{d} kernels pass gates 1-4, {d} known findings, {d}/{d} controls red, {d} skipped on this GPU\n", .{ t.passed, t.kernels, t.known, t.caught, t.controls, t.skipped });
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}

test {
    // Each area's own tests (its drift guards) run only when a test references its file.
    inline for (areas) |area| _ = area;
    _ = @import("spec.zig");
    _ = @import("metal.zig");
    _ = @import("limits.zig");
    _ = @import("offline.zig");
    _ = @import("host.zig");
}
