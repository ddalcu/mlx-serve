//! The launch's `--lora` adapter on a Gemma 4 pack, served unfused (`lora.LaunchAttach`): each named projection gets
//! a runtime `lora.Ref` that `Linear.forward` adds. A joined q|k|v or gate|up carries its parts' refs block-diagonal.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const lora = @import("../../sdk/weights/lora.zig");
const plugin = @import("plugin.zig");

const Owner = struct {
    m: *plugin.Loaded,
    pub fn own(o: Owner, a: mlx.mlx_array) !void {
        try o.m.owned.list.append(std.heap.c_allocator, a);
    }
};

/// Attach the launch's adapter for `model_dir` to the loaded trunk `m` (a no-op when the launch names none).
pub fn attach(m: *plugin.Loaded, model_dir: []const u8) !void {
    if (!lora.launchFor(model_dir).any()) return;
    const s = m.base.s;
    var at = (try lora.LaunchAttach.open(model_dir, .gemma4, .bfloat16, s)) orelse return;
    defer at.deinit();
    const o: Owner = .{ .m = m };
    const ref = lora.refOf;
    for (m.layers, 0..) |*L, i| {
        try at.one(o, i, "self_attn.q_proj", &L.attn.q, 0);
        if (L.attn.kv_source == null) {
            try at.one(o, i, "self_attn.k_proj", &L.attn.k, 0);
            // A K=V global layer aliases `v` to `k`; mirror `k`'s refs and absorb any `v_proj` entry as a no-op.
            if (L.attn.k_eq_v) {
                L.attn.v.lora_refs = L.attn.k.lora_refs;
                L.attn.v.lora_count = L.attn.k.lora_count;
                try at.skip(i, "self_attn.v_proj");
            } else {
                try at.one(o, i, "self_attn.v_proj", &L.attn.v, 0);
            }
        } else {
            // KV-shared layers never project k or v; accept `mlx-lm` adapter entries for them as no-ops.
            try at.skip(i, "self_attn.k_proj");
            try at.skip(i, "self_attn.v_proj");
        }
        try at.one(o, i, "self_attn.o_proj", &L.attn.o, 0);
        if (L.attn.qkv.built()) {
            if (try lora.joinRefs(&.{ ref(&L.attn.q), ref(&L.attn.k), ref(&L.attn.v) }, L.attn.qkv.widths[0..3], s)) |j| try at.set(o, &L.attn.qkv.lin, j);
        }
        try at.one(o, i, "mlp.gate_proj", &L.mlp.gate, 0);
        try at.one(o, i, "mlp.up_proj", &L.mlp.up, 0);
        try at.one(o, i, "mlp.down_proj", &L.mlp.down, 0);
        if (L.mlp.gu.built()) {
            if (try lora.joinRefs(&.{ ref(&L.mlp.gate), ref(&L.mlp.up) }, L.mlp.gu.widths[0..2], s)) |j| try at.set(o, &L.mlp.gu.lin, j);
        }
        if (L.ple) |*ple| {
            try at.one(o, i, "per_layer_input_gate", &ple.gate, 0);
            try at.one(o, i, "per_layer_projection", &ple.proj, 0);
        }
    }
    try at.finish(model_dir);
}
