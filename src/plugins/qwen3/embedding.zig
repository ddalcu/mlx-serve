//! Qwen3 BF16 embedding weights. Validate the whole pack before joining any layer.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const ld = @import("load.zig");
const device = @import("../../sdk/blocks/embed_device.zig");
const gemm_cuda = @import("../../sdk/blocks/linear/gemm_bf16_cuda.zig");
const quant_abi = @import("../../abi/quant.zig");
const log = @import("../../sdk/util/log.zig");
const Reader = ld.Reader;
const Config = @import("config.zig").Config;

pub fn eligible(r: *Reader, c: *const Config) bool {
    if (!c.join_gate_up or !device.enabled(r.s) or r.hasHead()) return false;
    if (c.intermediate_size % 128 != 0 or c.intermediate_size > std.math.maxInt(c_int) / 2 or c.hidden_size % 32 != 0) return false;
    const q = @as(u64, c.num_attention_heads) * c.head_dim;
    const kv = @as(u64, c.num_key_value_heads) * c.head_dim;
    const h = c.hidden_size;
    const i = c.intermediate_size;
    const names = [_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };
    const shapes = [_][2]u64{ .{ q, h }, .{ kv, h }, .{ kv, h }, .{ h, q }, .{ i, h }, .{ i, h }, .{ h, i } };
    var buf: [256]u8 = undefined;
    for (0..c.num_hidden_layers) |layer| for (names, shapes) |name, shape| {
        const key = r.name(&buf, "layers.{d}.{s}.weight", .{ layer, name }) catch return false;
        const w: mlx.mlx_array = .{ .ctx = r.src.tensor(key).ctx };
        if (w.ctx == null or mlx.mlx_array_dtype(w) != .bfloat16) return false;
        const dims = mlx.getShape(w);
        if (dims.len != 2 or dims[0] != shape[0] or dims[1] != shape[1]) return false;
        for ([_][]const u8{ "scales", "biases", "bias" }) |leaf| {
            if (r.has(r.name(&buf, "layers.{d}.{s}.{s}", .{ layer, name, leaf }) catch return false)) return false;
        }
    };
    return true;
}

/// The joined weight has no separate gate or up view. Materialize it before releasing either source.
pub fn join(r: *Reader, owned: *ld.Owned, layer: usize) !ld.Joined {
    var buf: [256]u8 = undefined;
    const gate = r.src.tensor(try r.name(&buf, "layers.{d}.mlp.gate_proj.weight", .{layer}));
    const up = r.src.tensor(try r.name(&buf, "layers.{d}.mlp.up_proj.weight", .{layer}));
    var g = ops.Graph.init(ld.gpa, r.s);
    defer g.deinit();
    const rows = try gemm_cuda.interleaveGateUp(&g, .{ .ctx = gate.ctx }, .{ .ctx = up.ctx });
    const w = try g.transpose(try g.contiguous(rows), &.{ 1, 0 });
    try ops.eval(w);
    const joined = g.escape(w);
    errdefer _ = mlx.mlx_array_free(joined);
    try owned.own(joined);
    for ([_]quant_abi.Array{ gate, up }) |a| {
        if (!r.src.releaseTensor(a)) log.warn("[qwen3] source retained a gate or up weight at layer {d}\n", .{layer});
    }
    const f = @divExact(ops.shape(w)[1], 2);
    return .{ .lin = .{ .w = joined }, .interleave8 = true, .widths = .{ f, f, 0, 0 } };
}

test "qwen3 embedding: interleaving leaves one tight copy and releases both source tensors" {
    const testing = std.testing;
    const resident = @import("../../sdk/weights/resident.zig");
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    var weights = resident.Weights.init(testing.allocator);
    try weights.put("model.layers.0.mlp.gate_proj.weight", g.escape(try g.ones(&.{ 256, 128 }, .bfloat16)));
    try weights.put("model.layers.0.mlp.up_proj.weight", g.escape(try g.zeros(&.{ 256, 128 }, .bfloat16)));
    var res = resident.Resident.adopt(weights);
    defer res.deinit();
    const src = res.source();
    var r: Reader = undefined;
    try r.open(&src, "{}", "model", s);
    defer r.close();
    var owned: ld.Owned = .{};
    defer owned.deinit();
    const j = try join(&r, &owned, 0);
    try testing.expectEqual(0, res.weights.count());
    try testing.expectEqual(1, owned.list.items.len);
    try testing.expectEqualSlices(c_int, &.{ 128, 512 }, ops.shape(j.lin.w));
    const st = mlx.arrayStridesIfAvailable(j.lin.w) orelse return error.LazyWeight;
    try testing.expect(st[0] == 1 and st[1] == 128);
}
