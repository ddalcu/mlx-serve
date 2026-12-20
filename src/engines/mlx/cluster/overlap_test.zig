//! CPU proofs of the collective schedule and the dense llama consumer.
const std = @import("std");
const testing = std.testing;
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const Graph = @import("../../../mlx/ops.zig").Graph;
const SlowReader = @import("../../../mlx/array.zig").SlowReader;
const now = @import("../../../sdk/util/io_util.zig").nowUsMonotonic;
const overlap = @import("overlap.zig");

// A lazy peer operand sleeps on the collective's CPU queue. B must compute before that operand even arrives.
const Loopback = struct {
    compute: *Graph,
    wire: *Graph,
    peer: mlx.mlx_array,
    sleep: *SlowReader,
    start_b: i64 = 0,
    end_b: i64 = 0,

    fn produce(ctx: *anyopaque, lo: u32, hi: u32, out: *abi.Array) callconv(.c) abi.Verdict {
        const self: *Loopback = @ptrCast(@alignCast(ctx));
        if (lo != 0) {
            const deadline = now(testing.io) + 1_000_000;
            while (self.sleep.start_us.load(.acquire) == 0 and now(testing.io) < deadline) std.Thread.yield() catch {};
            self.start_b = now(testing.io);
        }
        const g = self.compute;
        const x = g.fromSlice(f32, &.{ 1, 2, 3, 4, 5 }, &.{5}) catch return .refuse(.failed, "input");
        const rows = g.sliceAxis(x, 0, @intCast(lo), @intCast(hi)) catch return .refuse(.failed, "slice");
        const y = g.mul(rows, rows) catch return .refuse(.failed, "producer");
        if (lo != 0) {
            mlx.check(mlx.mlx_array_eval(y)) catch return .refuse(.failed, "compute");
            self.end_b = now(testing.io);
        }
        out.ctx = y.ctx;
        return .ok;
    }

    fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const self: *Loopback = @ptrCast(@alignCast(ctx.?));
        const y = self.wire.add(.{ .ctx = x.ctx }, self.peer) catch return .refuse(.failed, "sum");
        out.ctx = self.wire.escape(y).ctx;
        return .ok;
    }
};

test "prefill overlap: CPU loopback computes B while A's sum sleeps" {
    const bytes = try @import("../../../sdk/testing/fixture.zig").safetensors(testing.allocator, &.{.{ .name = "peer", .shape = &.{1}, .data = &.{10} }});
    defer testing.allocator.free(bytes);
    var slow: SlowReader = .{ .bytes = bytes, .delay_ms = 100 };
    const reader = mlx.mlx_io_reader_new(&slow, SlowReader.vtable);
    defer _ = mlx.mlx_io_reader_free(reader);
    const dev = mlx.mlx_device_new_type(.cpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const s = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(s);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    defer _ = mlx.mlx_synchronize(cpu);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    var wire = Graph.init(testing.allocator, cpu);
    defer wire.deinit();
    var map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    var meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try mlx.check(mlx.mlx_load_safetensors_reader(&map, &meta, reader, cpu));
    var peer = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(peer);
    try mlx.check(mlx.mlx_map_string_to_array_get(&peer, map, "peer"));
    var mock: Loopback = .{ .compute = &g, .wire = &wire, .peer = peer, .sleep = &slow };
    const d: abi.DistOps = .{ .ctx = &mock, .world_size = 2, .all_sum = &Loopback.sum, .all_gather = undefined };
    var out: [2]abi.Array = @splat(.{});
    try testing.expect(overlap.halves(&d, .{ .ctx = s.ctx }, 5, &mock, &Loopback.produce, &out).isOk());
    defer for (out) |a| {
        _ = mlx.mlx_array_free(.{ .ctx = a.ctx });
    };
    const joined = try g.concat(&.{ .{ .ctx = out[0].ctx }, .{ .ctx = out[1].ctx } }, 0);
    try testing.expectEqualSlices(f32, &.{ 11, 14, 19, 26, 35 }, try @import("../../../sdk/testing/parity.zig").hostF32(joined));
    const a = slow.start_us.load(.acquire);
    const end = slow.end_us.load(.acquire);
    std.debug.print("[overlap] us from A sum start: B start {d}, B computed {d}, A peer returned {d}\n", .{ mock.start_b - a, mock.end_b - a, end - a });
    try testing.expect(a > 0 and a <= mock.start_b and mock.start_b <= mock.end_b and mock.end_b < end);
}

test "llama prefill overlap: TP2 CPU F32 ranks, unsplit bits and TP1 relative L2" {
    for ([_][]const u8{ "llama", "mistral", "qwen2" }) |family| {
        try @import("../../../plugins/llama/plugin.zig").checkTensor(family, overlap.install);
    }
}

test "prefill overlap: an older DistOps keeps the original sum only" {
    const tp = @import("../../../sdk/bases/tp.zig");
    var d: abi.DistOps = .{ .world_size = 2, .all_sum = &Loopback.sum, .all_gather = undefined };
    overlap.install(&d);
    const ctx: abi.LoadCtx = .{ .model_dir = .{}, .dir = undefined, .parsed = undefined, .dist = &d };
    try testing.expect((try tp.Tp.fromLoadCtx(&ctx)).ops.?.prefill_halves != null);
    d.size = @offsetOf(abi.DistOps, "prefill_halves");
    const old = (try tp.Tp.fromLoadCtx(&ctx)).ops.?;
    try testing.expect(old.prefill_halves == null and old.all_sum == &Loopback.sum);
}
