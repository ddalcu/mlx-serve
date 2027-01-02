//! Tensor pair prefill. Submit A's sum before building B, and B's before the next stage reads A.
//! Only the consumer's first read fences its compute stream against the sum.
const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const Graph = @import("../../../mlx/ops.zig").Graph;
const Array = mlx.mlx_array;

pub fn install(d: *abi.DistOps) void {
    if (d.world_size == 2) d.prefill_halves = &halves;
}

pub fn halves(d: *const abi.DistOps, stream: abi.Stream, rows: u32, ctx: *anyopaque, produce: abi.DistOps.Producer, out: [*]abi.Array) callconv(.c) abi.Verdict {
    if (rows < 2) return .refuse(.failed, "empty prefill half");
    var g = Graph.init(std.heap.c_allocator, .{ .ctx = stream.ctx });
    defer g.deinit();
    const cut = rows / 2;
    var sums: [2]Array = undefined;
    for (&sums, 0..) |*sum, i| {
        var part: abi.Array = .{};
        const v = produce(ctx, if (i == 0) 0 else cut, if (i == 0) cut else rows, &part);
        if (!v.isOk()) return v;
        if (part.ctx == null) return .refuse(.failed, "empty partial");
        var x: abi.Array = .{};
        const w = d.all_sum(d.ctx, part, &x);
        if (!w.isOk()) return w;
        if (x.ctx == null) return .refuse(.failed, "empty sum");
        defer _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
        sum.* = halfHop(&g, .{ .ctx = x.ctx }) catch |e| return .{ .code = .failed, .why = .of(@errorName(e)) };
    }
    for (sums, 0..) |sum, i| out[i].ctx = g.escape(sum).ctx;
    return .ok;
}

// MLX streams belong to the inference thread. A separate CPU queue lets A's view finish while B is on the link.
pub const relay_tls = @import("../../../sdk/util/shared.zig").SharedThreadLocal(mlx.mlx_stream, "cluster_relay", .{}, @This());

pub fn halfHop(g: *Graph, x: Array) !Array {
    const vec = mlx.mlx_vector_array_new_value(x);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
    const relay = relay_tls.get();
    if (relay.ctx == null) {
        const dev = mlx.mlx_device_new_type(.cpu, 0);
        defer _ = mlx.mlx_device_free(dev);
        relay.* = mlx.mlx_stream_new_device(dev);
        if (relay.ctx == null) return error.DistFenceStream;
    }
    var cpu = Graph.init(g.a, relay.*);
    defer cpu.deinit();
    return aliasThrough(&cpu, g, x);
}

/// Two same-width views give the compute side an alias without changing bits. An identity view would elide the fence.
fn aliasThrough(first: *Graph, gpu: *Graph, x: Array) !Array {
    const dt = mlx.mlx_array_dtype(x);
    const bits: mlx.mlx_dtype = switch (mlx.mlx_array_itemsize(x)) {
        1 => .uint8,
        2 => .uint16,
        4 => .uint32,
        else => .uint64,
    };
    const other: mlx.mlx_dtype = if (dt != bits) bits else switch (bits) {
        .uint8 => .int8,
        .uint16 => .int16,
        .uint32 => .int32,
        else => .int64,
    };
    const view = try first.call(mlx.mlx_view, .{ x, other });
    return gpu.call(mlx.mlx_view, .{ view, dt });
}
