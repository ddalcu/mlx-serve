//! `Forward.bidirectional` on the qwen3_5 trunk: a prompt from an empty cache whose gated-attention layers read every
//! row; the GatedDeltaNet layers stay causal, so only the attention layers carry a late token back to row 0.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const sdk = @import("../../sdk/root.zig");
const trunk_mod = @import("../../sdk/bases/trunk.zig");
const qwen3_5 = @import("plugin.zig");

const testing = std.testing;

fn rowZero(a: std.mem.Allocator, trunk: *trunk_mod.Trunk, ids: []const u32, bidirectional: bool) ![]f32 {
    var cache = try trunk_mod.Cache.init(a, trunk.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const shape = [_]c_int{ 1, @intCast(ids.len) };
    const arr = mlx.mlx_array_new_data(ids.ptr, &shape, 2, .uint32);
    defer _ = mlx.mlx_array_free(arr);
    const h = try trunk.forward(&cache, arr, .{ .bidirectional = bidirectional });
    defer _ = mlx.mlx_array_free(h);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, h, .float32, trunk.s));
    try mlx.check(mlx.mlx_array_eval(f));
    const data = mlx.mlx_array_data_float32(f) orelse return error.MlxError;
    return a.dupe(f32, data[0..sdk.tiny_qwen35.hidden]);
}

// Bar: a changed last token leaves row 0 bit-equal causally and moves it bidirectionally, at the fused-SDPA row
// count and below it; a continuation is refused.
test "qwen3_5 bidirectional: a late token reaches row 0 only when the prompt is read both ways" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var t = sdk.tensors.Tensors.init(arena.allocator(), 91);
    try sdk.tiny_qwen35.weights(&t);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = sdk.tiny_qwen35.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try t.bytes() });
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var trunk = try trunk_mod.Trunk.parse(io, a, dir, &.{&qwen3_5.table}, "{}");
    var loaded = false;
    defer trunk.close(loaded);
    try trunk.load(io, a, dir, mlx.gpuStream(), null);
    loaded = true;

    for ([_]usize{ 16, 5 }) |n| {
        var base: [16]u32 = undefined;
        for (base[0..n], 0..) |*x, i| x.* = @intCast(40 + 7 * i);
        var late = base;
        late[n - 1] += 1;
        const causal_a = try rowZero(a, &trunk, base[0..n], false);
        defer a.free(causal_a);
        const causal_b = try rowZero(a, &trunk, late[0..n], false);
        defer a.free(causal_b);
        try testing.expectEqualSlices(f32, causal_a, causal_b);
        const both_a = try rowZero(a, &trunk, base[0..n], true);
        defer a.free(both_a);
        const both_b = try rowZero(a, &trunk, late[0..n], true);
        defer a.free(both_b);
        try testing.expect(!std.mem.eql(f32, both_a, both_b));
    }

    // A continuation past position 0 cannot be read both ways: refused (`BidirectionalNeedsWholePrompt`), not run causally.
    var cache = try trunk_mod.Cache.init(a, trunk.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const ids = [_]u32{ 40, 47, 54 };
    const shape = [_]c_int{ 1, 3 };
    const arr = mlx.mlx_array_new_data(&ids, &shape, 2, .uint32);
    defer _ = mlx.mlx_array_free(arr);
    const h = try trunk.forward(&cache, arr, .{});
    _ = mlx.mlx_array_free(h);
    try testing.expectError(error.TrunkForwardFailed, trunk.forward(&cache, arr, .{ .bidirectional = true }));
}
