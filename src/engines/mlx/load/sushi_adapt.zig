//! Sushi packs at load: the tensor moves `sdk/quant/exl3/sushi_pack.zig` provides, applied per the model's config
//! (GLM-5-Next layouts).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const Weights = @import("../../../sdk/weights/resident.zig").Weights;
const ModelConfig = model_mod.ModelConfig;
const renameHyperConnections = @import("../../../sdk/quant/exl3/sushi_pack.zig").renameHyperConnections;
const splitKvB = @import("../../../sdk/quant/exl3/sushi_pack.zig").splitKvB;
const renameGlmMtp = @import("../../../sdk/quant/exl3/sushi_pack.zig").renameGlmMtp;

/// Also serves NVIDIA's ModelOpt GLM pack and GLM's streaming packs (`expert_bank`), which ship the same source layout.
pub fn adapt(config: *const ModelConfig, weights: *Weights, s: mlx.mlx_stream) !void {
    if (config.exl3 == null and !config.modelopt and !config.expert_bank) return;
    // A streaming pack keeps the NextN layer past the trunk under the release's names.
    if (config.isGlm5() and config.expert_bank) try renameGlmMtp(weights, "model.language_model", config.num_hidden_layers);
    if (config.isGlm5()) {
        try renameHyperConnections(weights);
        try splitKvB(weights, .{
            .heads = config.num_attention_heads,
            .nope = config.dsa_head_dim,
            .v = config.dsa_head_dim,
            .latent = config.dsa_kv_lora_rank,
        }, s);
    }
}
