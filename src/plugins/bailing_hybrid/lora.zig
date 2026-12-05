//! The launch's `--lora` adapter on a Ling 3.0 pack, served unfused (`lora.LaunchAttach`): each named projection gets
//! a runtime `lora.Ref` that `Model.mm` adds. A joined q|k|v or gate|up carries its parts' refs block-diagonal.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const lora = @import("../../sdk/weights/lora.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");

const Array = mlx.mlx_array;

pub const Error = error{ LoraStreamedPack, LoraUnsupportedLayout };

const Owner = struct {
    m: *trunk.Model,
    pub fn own(o: Owner, a: Array) !void {
        try o.m.owned.append(std.heap.c_allocator, a);
    }
};

/// Attach the launch's adapter for `model_dir` to the loaded trunk `m` (a no-op when the launch names none).
pub fn attach(m: *trunk.Model, model_dir: []const u8) !void {
    if (!lora.launchFor(model_dir).any()) return;
    if (m.c.streamed_bank or m.bank != null or m.experts != null) return error.LoraStreamedPack;
    // `Model.embedding` hands the trunk bf16 activations whatever the pack stores.
    var at = (try lora.LaunchAttach.open(model_dir, .bailing_hybrid, .bfloat16, m.s)) orelse return;
    defer at.deinit();
    const o: Owner = .{ .m = m };
    const cf = m.c;
    for (m.layers, 0..) |*L, i| {
        switch (L.mixer) {
            .kda => |*k| {
                if (k.in.built() or k.a2.w.ctx != null or k.z2.w.ctx != null) return error.LoraUnsupportedLayout;
                const names = [_][]const u8{ "attention.q_proj", "attention.k_proj", "attention.v_proj" };
                if (k.qkv.w.ctx != null) {
                    // q|k|v joined at load: each part's ref, then the block-diagonal join on the joined projection.
                    const kw: c_int = @intCast(cf.linear_num_key_heads * cf.linear_key_head_dim);
                    const vw: c_int = @intCast(cf.linear_num_value_heads * cf.linear_value_head_dim);
                    const widths = [3]c_int{ kw, kw, vw };
                    const in, const out = try lora.projDims(&k.qkv);
                    if (in != @as(c_int, @intCast(cf.hidden_size)) or out != kw + kw + vw) return error.LoraUnsupportedLayout;
                    var parts: [3]?lora.Ref = .{ null, null, null };
                    defer for (parts) |p| if (p) |r| {
                        _ = mlx.mlx_array_free(r.at);
                        _ = mlx.mlx_array_free(r.bt);
                    };
                    for (&parts, names, widths) |*p, name, w| p.* = try at.ref(i, name, in, w, null, 0);
                    var ptrs: [3]?*const lora.Ref = undefined;
                    for (&ptrs, &parts) |*q, *p| q.* = if (p.*) |*r| r else null;
                    if (try lora.joinRefs(&ptrs, &widths, m.s)) |j| try at.set(o, &k.qkv, j);
                } else for (&k.qkv_parts, names) |*p, name| try at.one(o, i, name, p, 0);
                try at.one(o, i, "attention.g_proj", &k.z, 0);
                try at.one(o, i, "attention.f_proj", &k.a, 0);
                try at.one(o, i, "attention.b_proj", &k.b, 0);
                try at.one(o, i, "attention.o_proj", &k.out, 0);
            },
            .mla => |*a| {
                try at.one(o, i, "attention.q_proj", &a.q, 0);
                try at.one(o, i, "attention.q_a_proj", &a.q_a, 0);
                try at.one(o, i, "attention.q_b_proj", &a.q_b, 0);
                try at.one(o, i, "attention.kv_a_proj_with_mqa", &a.kv_a, 0);
                try at.one(o, i, "attention.kv_b_proj", &a.kv_b, 0);
                try at.one(o, i, "attention.g_proj", &a.g, 0);
                try at.one(o, i, "attention.dense", &a.o, 0);
            },
            .dsa => return error.LoraUnsupportedLayout,
        }
        switch (L.mlp) {
            .dense => |*d| {
                try at.one(o, i, "mlp.gate_proj", &d.gate, 0);
                try at.one(o, i, "mlp.up_proj", &d.up, 0);
                try at.one(o, i, "mlp.down_proj", &d.down, 0);
                if (d.gu.built()) if (try lora.joinRefs(&.{ lora.refOf(&d.gate), lora.refOf(&d.up) }, d.gu.widths[0..2], m.s)) |j| try at.set(o, &d.gu.lin, j);
            },
            .moe => |*mw| if (mw.shared) |*se| {
                try at.one(o, i, "mlp.shared_experts.gate_proj", &se.gate, 0);
                try at.one(o, i, "mlp.shared_experts.up_proj", &se.up, 0);
                try at.one(o, i, "mlp.shared_experts.down_proj", &se.down, 0);
                // A model's own one-kernel MoE reads the shared expert's raw weights.
                if (mw.fused != null and (se.gate.lora_count + se.up.lora_count + se.down.lora_count) > 0) return error.LoraUnsupportedLayout;
            },
        }
    }
    try at.finish(model_dir);
}
