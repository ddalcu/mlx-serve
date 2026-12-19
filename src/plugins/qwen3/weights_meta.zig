//! Validate every resident projection before allocating any row padding.

const mlx = @import("../../mlx/ffi.zig");
const Reader = @import("load.zig").Reader;
const Config = @import("config.zig").Config;

pub fn padsWeights(r: *Reader, c: *const Config) bool {
    if (r.hasHead()) return false;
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
        for ([_][]const u8{ "scales", "bias" }) |leaf| {
            if (r.has(r.name(&buf, "layers.{d}.{s}.{s}", .{ layer, name, leaf }) catch return false)) return false;
        }
    };
    return true;
}
