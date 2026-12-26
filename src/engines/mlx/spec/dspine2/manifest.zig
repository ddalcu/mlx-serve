//! Tensor manifest of the shipped Qwen4-35B-A3B-DSpine2-b8 checkpoint
//! (`tencent/Qwen4-35B-A3B-DSpine2-b8` @ 52c91fbb, `model.safetensors`,
//! 244 tensors, all bf16 / f32 / bool / i32 / i64 — never quantized).
//!
//! Pure std: the loader validates the checkpoint against this table and the
//! draft graph addresses tensors by name; tests can check the table against
//! the config geometry without MLX.

const std = @import("std");
const config_mod = @import("config.zig");

pub const Dtype = enum { bf16, f32, bool, i32, i64 };

pub const Tensor = struct {
    name: []const u8,
    shape: []const u32,
    dtype: Dtype,
};

pub const tensors = [_]Tensor{
    .{ .name = "aux_fusion.down.weight", .shape = &.{ 512, 10240 }, .dtype = .bf16 },
    .{ .name = "aux_fusion.norms.0.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "aux_fusion.norms.1.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "aux_fusion.norms.2.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "aux_fusion.norms.3.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "aux_fusion.norms.4.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "aux_fusion.up.weight", .shape = &.{ 2048, 512 }, .dtype = .bf16 },
    .{ .name = "bridge.adj_v.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.centroids_raw", .shape = &.{ 1024, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.centroids_unit", .shape = &.{ 1024, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.cluster_is_novel", .shape = &.{ 1024, 256 }, .dtype = .bool },
    .{ .name = "bridge.cluster_routers.0.weight", .shape = &.{ 1024, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.cluster_routers.1.weight", .shape = &.{ 1024, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.cluster_routers.2.weight", .shape = &.{ 1024, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.cluster_routers.3.weight", .shape = &.{ 1024, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.cluster_token_ids", .shape = &.{ 1024, 256 }, .dtype = .i32 },
    .{ .name = "bridge.cluster_valid_mask", .shape = &.{ 1024, 256 }, .dtype = .bool },
    .{ .name = "bridge.core_ids", .shape = &.{ 8192 }, .dtype = .i64 },
    .{ .name = "bridge.ctx_mods.0.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.ctx_mods.1.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.ctx_mods.2.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.ctx_mods.3.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.emb_norms.0.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.emb_norms.1.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.emb_norms.2.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.emb_norms.3.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.gate_biases", .shape = &.{ 4, 512 }, .dtype = .f32 },
    .{ .name = "bridge.gate_e.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.gate_q.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.innov_down.weight", .shape = &.{ 384, 2560 }, .dtype = .bf16 },
    .{ .name = "bridge.innov_norm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.innov_up.weight", .shape = &.{ 2048, 384 }, .dtype = .bf16 },
    .{ .name = "bridge.pfx_k.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.pfx_q.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.pfx_v.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.raw_inv_temp", .shape = &.{ 4 }, .dtype = .f32 },
    .{ .name = "bridge.read_down.0.weight", .shape = &.{ 384, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_down.1.weight", .shape = &.{ 384, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_down.2.weight", .shape = &.{ 384, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_down.3.weight", .shape = &.{ 384, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_gate.0.weight", .shape = &.{ 384, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_gate.1.weight", .shape = &.{ 384, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_gate.2.weight", .shape = &.{ 384, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_gate.3.weight", .shape = &.{ 384, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_norms.0.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_norms.1.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_norms.2.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_norms.3.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.read_res_scales", .shape = &.{ 4 }, .dtype = .f32 },
    .{ .name = "bridge.read_up.0.weight", .shape = &.{ 2048, 384 }, .dtype = .bf16 },
    .{ .name = "bridge.read_up.1.weight", .shape = &.{ 2048, 384 }, .dtype = .bf16 },
    .{ .name = "bridge.read_up.2.weight", .shape = &.{ 2048, 384 }, .dtype = .bf16 },
    .{ .name = "bridge.read_up.3.weight", .shape = &.{ 2048, 384 }, .dtype = .bf16 },
    .{ .name = "bridge.rec_gate_biases", .shape = &.{ 3, 512 }, .dtype = .f32 },
    .{ .name = "bridge.spine_norm.weight", .shape = &.{ 512 }, .dtype = .bf16 },
    .{ .name = "bridge.state_norms.0.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.state_norms.1.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.state_norms.2.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.state_norms.3.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.steer_e_projs.0.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.steer_e_projs.1.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.steer_e_projs.2.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.steer_e_projs.3.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "bridge.steer_out_projs.0.weight", .shape = &.{ 2048, 1024 }, .dtype = .bf16 },
    .{ .name = "bridge.steer_out_projs.1.weight", .shape = &.{ 2048, 1024 }, .dtype = .bf16 },
    .{ .name = "bridge.steer_out_projs.2.weight", .shape = &.{ 2048, 1024 }, .dtype = .bf16 },
    .{ .name = "bridge.steer_out_projs.3.weight", .shape = &.{ 2048, 1024 }, .dtype = .bf16 },
    .{ .name = "bridge.steer_scales", .shape = &.{ 4 }, .dtype = .f32 },
    .{ .name = "bridge.write_projs.0.weight", .shape = &.{ 2048, 512 }, .dtype = .bf16 },
    .{ .name = "bridge.write_projs.1.weight", .shape = &.{ 2048, 512 }, .dtype = .bf16 },
    .{ .name = "bridge.write_projs.2.weight", .shape = &.{ 2048, 512 }, .dtype = .bf16 },
    .{ .name = "bridge.write_projs.3.weight", .shape = &.{ 2048, 512 }, .dtype = .bf16 },
    .{ .name = "bridge.write_scales", .shape = &.{ 4 }, .dtype = .f32 },
    .{ .name = "context_norm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "context_proj.weight", .shape = &.{ 2048, 12288 }, .dtype = .bf16 },
    .{ .name = "layer_fusion_weights", .shape = &.{ 5, 6 }, .dtype = .f32 },
    .{ .name = "layers.0.attn_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.attn_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.ctx_inject_gate", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.ctx_inject_proj.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.input_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.mlp.down_proj.weight", .shape = &.{ 2048, 6144 }, .dtype = .bf16 },
    .{ .name = "layers.0.mlp.gate_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.mlp.up_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.mlp_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.mlp_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.post_attention_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.qsa_reader.k_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.0.qsa_reader.k_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.qsa_reader.o_adapt_down.weight", .shape = &.{ 256, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.qsa_reader.o_adapt_up.weight", .shape = &.{ 2048, 256 }, .dtype = .bf16 },
    .{ .name = "layers.0.qsa_reader.o_proj.weight", .shape = &.{ 2048, 4096 }, .dtype = .bf16 },
    .{ .name = "layers.0.qsa_reader.q_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.0.qsa_reader.q_proj.weight", .shape = &.{ 8192, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.0.qsa_reader.q_scale", .shape = &.{ 16, 256 }, .dtype = .bf16 },
    .{ .name = "layers.0.qsa_reader.sink_logits", .shape = &.{ 16 }, .dtype = .f32 },
    .{ .name = "layers.0.qsa_reader.v_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.attn_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.attn_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.ctx_inject_gate", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.ctx_inject_proj.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.input_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.mlp.down_proj.weight", .shape = &.{ 2048, 6144 }, .dtype = .bf16 },
    .{ .name = "layers.1.mlp.gate_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.mlp.up_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.mlp_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.mlp_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.post_attention_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.qsa_reader.k_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.1.qsa_reader.k_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.qsa_reader.o_adapt_down.weight", .shape = &.{ 256, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.qsa_reader.o_adapt_up.weight", .shape = &.{ 2048, 256 }, .dtype = .bf16 },
    .{ .name = "layers.1.qsa_reader.o_proj.weight", .shape = &.{ 2048, 4096 }, .dtype = .bf16 },
    .{ .name = "layers.1.qsa_reader.q_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.1.qsa_reader.q_proj.weight", .shape = &.{ 8192, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.1.qsa_reader.q_scale", .shape = &.{ 16, 256 }, .dtype = .bf16 },
    .{ .name = "layers.1.qsa_reader.sink_logits", .shape = &.{ 16 }, .dtype = .f32 },
    .{ .name = "layers.1.qsa_reader.v_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.attn_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.attn_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.clsm_gate.base_scale", .shape = &.{ 2048 }, .dtype = .f32 },
    .{ .name = "layers.2.clsm_gate.gate_up.weight", .shape = &.{ 2048, 128 }, .dtype = .bf16 },
    .{ .name = "layers.2.clsm_gate.h_down.weight", .shape = &.{ 128, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.clsm_gate.s_down.bias", .shape = &.{ 128 }, .dtype = .f32 },
    .{ .name = "layers.2.clsm_gate.s_down.weight", .shape = &.{ 128, 32 }, .dtype = .f32 },
    .{ .name = "layers.2.ctx_inject_gate", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.ctx_inject_proj.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.gdn_reader.conv_q_weight", .shape = &.{ 2048, 4 }, .dtype = .bf16 },
    .{ .name = "layers.2.gdn_reader.in_proj_z.weight", .shape = &.{ 4096, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.gdn_reader.norm.weight", .shape = &.{ 128 }, .dtype = .bf16 },
    .{ .name = "layers.2.gdn_reader.out_proj.weight", .shape = &.{ 2048, 4096 }, .dtype = .bf16 },
    .{ .name = "layers.2.gdn_reader.q_proj.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.input_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.mlp.down_proj.weight", .shape = &.{ 2048, 6144 }, .dtype = .bf16 },
    .{ .name = "layers.2.mlp.gate_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.mlp.up_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.mlp_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.mlp_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.post_attention_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.qsa_reader.k_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.2.qsa_reader.k_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.qsa_reader.o_adapt_down.weight", .shape = &.{ 256, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.qsa_reader.o_adapt_up.weight", .shape = &.{ 2048, 256 }, .dtype = .bf16 },
    .{ .name = "layers.2.qsa_reader.o_proj.weight", .shape = &.{ 2048, 4096 }, .dtype = .bf16 },
    .{ .name = "layers.2.qsa_reader.q_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.2.qsa_reader.q_proj.weight", .shape = &.{ 8192, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.2.qsa_reader.q_scale", .shape = &.{ 16, 256 }, .dtype = .bf16 },
    .{ .name = "layers.2.qsa_reader.sink_logits", .shape = &.{ 16 }, .dtype = .f32 },
    .{ .name = "layers.2.qsa_reader.v_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.attn_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.attn_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.clsm_gate.base_scale", .shape = &.{ 2048 }, .dtype = .f32 },
    .{ .name = "layers.3.clsm_gate.gate_up.weight", .shape = &.{ 2048, 128 }, .dtype = .bf16 },
    .{ .name = "layers.3.clsm_gate.h_down.weight", .shape = &.{ 128, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.clsm_gate.s_down.bias", .shape = &.{ 128 }, .dtype = .f32 },
    .{ .name = "layers.3.clsm_gate.s_down.weight", .shape = &.{ 128, 32 }, .dtype = .f32 },
    .{ .name = "layers.3.ctx_inject_gate", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.ctx_inject_proj.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.gdn_reader.A_log", .shape = &.{ 32 }, .dtype = .f32 },
    .{ .name = "layers.3.gdn_reader.conv_kv_weight", .shape = &.{ 6144, 4 }, .dtype = .bf16 },
    .{ .name = "layers.3.gdn_reader.conv_q_weight", .shape = &.{ 2048, 4 }, .dtype = .bf16 },
    .{ .name = "layers.3.gdn_reader.dt_bias", .shape = &.{ 32 }, .dtype = .f32 },
    .{ .name = "layers.3.gdn_reader.in_proj_a.weight", .shape = &.{ 32, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.gdn_reader.in_proj_b.weight", .shape = &.{ 32, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.gdn_reader.in_proj_z.weight", .shape = &.{ 4096, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.gdn_reader.kv_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.gdn_reader.norm.weight", .shape = &.{ 128 }, .dtype = .bf16 },
    .{ .name = "layers.3.gdn_reader.out_proj.weight", .shape = &.{ 2048, 4096 }, .dtype = .bf16 },
    .{ .name = "layers.3.gdn_reader.q_proj.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.input_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.mlp.down_proj.weight", .shape = &.{ 2048, 6144 }, .dtype = .bf16 },
    .{ .name = "layers.3.mlp.gate_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.mlp.up_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.mlp_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.mlp_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.post_attention_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.qsa_reader.k_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.3.qsa_reader.k_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.qsa_reader.o_adapt_down.weight", .shape = &.{ 256, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.qsa_reader.o_adapt_up.weight", .shape = &.{ 2048, 256 }, .dtype = .bf16 },
    .{ .name = "layers.3.qsa_reader.o_proj.weight", .shape = &.{ 2048, 4096 }, .dtype = .bf16 },
    .{ .name = "layers.3.qsa_reader.q_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.3.qsa_reader.q_proj.weight", .shape = &.{ 8192, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.3.qsa_reader.q_scale", .shape = &.{ 16, 256 }, .dtype = .bf16 },
    .{ .name = "layers.3.qsa_reader.sink_logits", .shape = &.{ 16 }, .dtype = .f32 },
    .{ .name = "layers.3.qsa_reader.v_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.attn_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.attn_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.clsm_gate.base_scale", .shape = &.{ 2048 }, .dtype = .f32 },
    .{ .name = "layers.4.clsm_gate.gate_up.weight", .shape = &.{ 2048, 128 }, .dtype = .bf16 },
    .{ .name = "layers.4.clsm_gate.h_down.weight", .shape = &.{ 128, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.clsm_gate.s_down.bias", .shape = &.{ 128 }, .dtype = .f32 },
    .{ .name = "layers.4.clsm_gate.s_down.weight", .shape = &.{ 128, 32 }, .dtype = .f32 },
    .{ .name = "layers.4.ctx_inject_gate", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.ctx_inject_proj.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.gdn_reader.A_log", .shape = &.{ 32 }, .dtype = .f32 },
    .{ .name = "layers.4.gdn_reader.conv_kv_weight", .shape = &.{ 6144, 4 }, .dtype = .bf16 },
    .{ .name = "layers.4.gdn_reader.conv_q_weight", .shape = &.{ 2048, 4 }, .dtype = .bf16 },
    .{ .name = "layers.4.gdn_reader.dt_bias", .shape = &.{ 32 }, .dtype = .f32 },
    .{ .name = "layers.4.gdn_reader.in_proj_a.weight", .shape = &.{ 32, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.gdn_reader.in_proj_b.weight", .shape = &.{ 32, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.gdn_reader.in_proj_z.weight", .shape = &.{ 4096, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.gdn_reader.kv_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.gdn_reader.norm.weight", .shape = &.{ 128 }, .dtype = .bf16 },
    .{ .name = "layers.4.gdn_reader.out_proj.weight", .shape = &.{ 2048, 4096 }, .dtype = .bf16 },
    .{ .name = "layers.4.gdn_reader.q_proj.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.input_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.mlp.down_proj.weight", .shape = &.{ 2048, 6144 }, .dtype = .bf16 },
    .{ .name = "layers.4.mlp.gate_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.mlp.up_proj.weight", .shape = &.{ 6144, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.mlp_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.mlp_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.post_attention_layernorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.qsa_reader.k_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.4.qsa_reader.k_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.qsa_reader.o_adapt_down.weight", .shape = &.{ 256, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.qsa_reader.o_adapt_up.weight", .shape = &.{ 2048, 256 }, .dtype = .bf16 },
    .{ .name = "layers.4.qsa_reader.o_proj.weight", .shape = &.{ 2048, 4096 }, .dtype = .bf16 },
    .{ .name = "layers.4.qsa_reader.q_norm.weight", .shape = &.{ 256 }, .dtype = .bf16 },
    .{ .name = "layers.4.qsa_reader.q_proj.weight", .shape = &.{ 8192, 2048 }, .dtype = .bf16 },
    .{ .name = "layers.4.qsa_reader.q_scale", .shape = &.{ 16, 256 }, .dtype = .bf16 },
    .{ .name = "layers.4.qsa_reader.sink_logits", .shape = &.{ 16 }, .dtype = .f32 },
    .{ .name = "layers.4.qsa_reader.v_proj.weight", .shape = &.{ 512, 2048 }, .dtype = .bf16 },
    .{ .name = "mtp_slot0.eh_proj.weight", .shape = &.{ 2048, 4096 }, .dtype = .bf16 },
    .{ .name = "mtp_slot0.enorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "mtp_slot0.gate", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "mtp_slot0.hnorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "norm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "slot_init.down.weight", .shape = &.{ 3072, 4096 }, .dtype = .bf16 },
    .{ .name = "slot_init.enorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "slot_init.hnorm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "slot_init.slot_embed", .shape = &.{ 6, 2048 }, .dtype = .bf16 },
    .{ .name = "slot_init.up", .shape = &.{ 6, 512, 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.down_proj.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.embed_norm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.gate_proj.weight", .shape = &.{ 2048, 6144 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.h_norm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.lm_norm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.pfx_k.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.pfx_norm.weight", .shape = &.{ 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.pfx_o.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.pfx_q.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.pfx_v.weight", .shape = &.{ 2048, 2048 }, .dtype = .bf16 },
    .{ .name = "tail_corrector.up_proj.weight", .shape = &.{ 2048, 6144 }, .dtype = .bf16 },
};

pub const Geometry = struct {
    hidden_size: u32,
    intermediate_size: u32,
    num_layers: u32,
    qsa_num_heads: u32,
    qsa_head_dim: u32,
    qsa_num_kv_heads: u32,
    qsp_core_k: u32,
    qsp_num_clusters: u32,
    qsp_cluster_cap: u32,
    qsp_translator_rank: u32,
    qsp_spine_dim: u32,
    aux_fusion_rank: u32,
    ctx_slot_rank: u32,
    vocab_size_hint: u32,
};

/// Geometry read off the manifest itself (single source of truth: the
/// checkpoint tensor shapes). `vocab_size` never appears in a tensor (the
/// draft has no embed / lm_head of its own).
pub fn geometry() Geometry {
    return .{
        .hidden_size = tensors[find("norm.weight").?].shape[0],
        .intermediate_size = tensors[find("layers.0.mlp.gate_proj.weight").?].shape[0],
        .num_layers = countLayers(),
        .qsa_num_heads = tensors[find("layers.0.qsa_reader.q_scale").?].shape[0],
        .qsa_head_dim = tensors[find("layers.0.qsa_reader.q_norm.weight").?].shape[0],
        .qsa_num_kv_heads = tensors[find("layers.0.qsa_reader.k_proj.weight").?].shape[0] / tensors[find("layers.0.qsa_reader.q_norm.weight").?].shape[0],
        .qsp_core_k = tensors[find("bridge.core_ids").?].shape[0],
        .qsp_num_clusters = tensors[find("bridge.centroids_raw").?].shape[0],
        .qsp_cluster_cap = tensors[find("bridge.cluster_token_ids").?].shape[1],
        .qsp_translator_rank = tensors[find("bridge.innov_down.weight").?].shape[0],
        .qsp_spine_dim = tensors[find("bridge.spine_norm.weight").?].shape[0],
        .aux_fusion_rank = tensors[find("aux_fusion.up.weight").?].shape[1],
        .ctx_slot_rank = tensors[find("slot_init.up").?].shape[1],
        .vocab_size_hint = 0,
    };
}

fn countLayers() u32 {
    // Layers are numbered from 0; count entries `layers.<n>.input_layernorm.weight`.
    var i: u32 = 0;
    var buf: [64]u8 = undefined;
    while (i < 64) : (i += 1) {
        const name = std.fmt.bufPrint(&buf, "layers.{d}.input_layernorm.weight", .{i}) catch return i;
        if (find(name) == null) return i;
    }
    return i;
}

/// Index of `name` in `tensors`, or null.
pub fn find(name: []const u8) ?usize {
    for (tensors, 0..) |t, i| {
        if (std.mem.eql(u8, t.name, name)) return i;
    }
    return null;
}

/// The tensor's declared shape when the manifest has `name`.
pub fn shapeOf(name: []const u8) ?[]const u32 {
    const i = find(name) orelse return null;
    return tensors[i].shape;
}

/// Validate `cfg` against the checkpoint geometry this port implements.
pub fn validateConfig(cfg: *const config_mod.Config) !void {
    const g = geometry();
    if (cfg.hidden_size != g.hidden_size) return error.Dspine2GeometryMismatch;
    if (cfg.intermediate_size != g.intermediate_size) return error.Dspine2GeometryMismatch;
    if (cfg.num_hidden_layers != g.num_layers) return error.Dspine2GeometryMismatch;
    if (cfg.qsa_num_heads != g.qsa_num_heads) return error.Dspine2GeometryMismatch;
    if (cfg.qsa_head_dim != g.qsa_head_dim) return error.Dspine2GeometryMismatch;
    if (cfg.qsa_num_kv_heads != g.qsa_num_kv_heads) return error.Dspine2GeometryMismatch;
    if (cfg.qsp_core_k != g.qsp_core_k) return error.Dspine2GeometryMismatch;
    if (cfg.qsp_num_clusters != g.qsp_num_clusters) return error.Dspine2GeometryMismatch;
    if (cfg.qsp_cluster_cap != g.qsp_cluster_cap) return error.Dspine2GeometryMismatch;
    if (cfg.qsp_translator_rank != g.qsp_translator_rank) return error.Dspine2GeometryMismatch;
    if (cfg.qsp_spine_dim != g.qsp_spine_dim) return error.Dspine2GeometryMismatch;
    if (cfg.aux_fusion_rank != g.aux_fusion_rank) return error.Dspine2GeometryMismatch;
    if (cfg.ctx_slot_rank != g.ctx_slot_rank) return error.Dspine2GeometryMismatch;
    if (cfg.qsa_rotary_dim != 64) return error.Dspine2GeometryMismatch;
    if (cfg.qsp_num_heads != 8) return error.Dspine2GeometryMismatch;
    if (cfg.qsp_top_clusters != 2) return error.Dspine2GeometryMismatch;
    if (cfg.tail_intermediate_size != cfg.hidden_size) return error.Dspine2GeometryMismatch;
    if (cfg.tail_num_heads != cfg.qsa_num_heads) return error.Dspine2GeometryMismatch;
    // Geometry the draft graph hard-codes (SLOTS=7, 4-tap conv grouped by 16,
    // top-k shortlist sizes).
    if (cfg.block_size != 8 or cfg.num_proposals != 7) return error.Dspine2GeometryMismatch;
    if (cfg.conv_kernel_size != 2 or cfg.conv_group_size != 16) return error.Dspine2GeometryMismatch;
    if (cfg.k_sel != 2048 or cfg.w_loc != 512 or cfg.pass1_topk_cand != 1024) return error.Dspine2GeometryMismatch;
    if (cfg.tail_num_heads != 16) return error.Dspine2GeometryMismatch;
    // Shapes that the checkpoint fixes and no config field names.
    const conv_rank: u32 = tensors[find("layers.0.attn_conv.kernel_projection.weight").?].shape[0];
    if (conv_rank != cfg.hidden_size / 4) return error.Dspine2GeometryMismatch;
    const gdn_width: u32 = tensors[find("layers.2.gdn_reader.out_proj.weight").?].shape[1];
    if (gdn_width != 2 * cfg.hidden_size) return error.Dspine2GeometryMismatch;
    // All five draft layers read the five target QSA layers, one each; the
    // catalog check keeps the manifest/config pairing honest.
    if (cfg.target_layer_ids.len != g.num_layers) return error.Dspine2GeometryMismatch;
}

test "dspine2 manifest: 244 unique tensors and expected dtypes" {
    try std.testing.expectEqual(@as(usize, 244), tensors.len);
    var seen = std.StringHashMap(void).init(std.testing.allocator);
    defer seen.deinit();
    for (tensors) |t| {
        try std.testing.expect(t.shape.len >= 1 and t.shape.len <= 3);
        const gop = try seen.getOrPut(t.name);
        try std.testing.expect(!gop.found_existing);
    }
}

test "dspine2 manifest: geometry matches the shipped config" {
    const cfg = try config_mod.parseFromJson(std.testing.allocator, config_mod.shipped_config_json);
    try validateConfig(&cfg);
    const g = geometry();
    try std.testing.expectEqual(@as(u32, 2048), g.hidden_size);
    try std.testing.expectEqual(@as(u32, 6144), g.intermediate_size);
    try std.testing.expectEqual(@as(u32, 5), g.num_layers);
    try std.testing.expectEqual(@as(u32, 16), g.qsa_num_heads);
    try std.testing.expectEqual(@as(u32, 256), g.qsa_head_dim);
    try std.testing.expectEqual(@as(u32, 2), g.qsa_num_kv_heads);
    try std.testing.expectEqual(@as(u32, 8192), g.qsp_core_k);
    try std.testing.expectEqual(@as(u32, 1024), g.qsp_num_clusters);
    try std.testing.expectEqual(@as(u32, 256), g.qsp_cluster_cap);
    try std.testing.expectEqual(@as(u32, 384), g.qsp_translator_rank);
    try std.testing.expectEqual(@as(u32, 512), g.qsp_spine_dim);
    try std.testing.expectEqual(@as(u32, 512), g.aux_fusion_rank);
    try std.testing.expectEqual(@as(u32, 512), g.ctx_slot_rank);
}

test "dspine2 manifest: dtypes of the non-bf16 tensors" {
    try std.testing.expectEqual(Dtype.f32, tensors[find("layer_fusion_weights").?].dtype);
    try std.testing.expectEqual(Dtype.f32, tensors[find("bridge.gate_biases").?].dtype);
    try std.testing.expectEqual(Dtype.bool, tensors[find("bridge.cluster_valid_mask").?].dtype);
    try std.testing.expectEqual(Dtype.i32, tensors[find("bridge.cluster_token_ids").?].dtype);
    try std.testing.expectEqual(Dtype.i64, tensors[find("bridge.core_ids").?].dtype);
    try std.testing.expectEqual(Dtype.bf16, tensors[find("bridge.centroids_raw").?].dtype);
    try std.testing.expectEqual(Dtype.bf16, tensors[find("layers.0.qsa_reader.q_scale").?].dtype);
}
