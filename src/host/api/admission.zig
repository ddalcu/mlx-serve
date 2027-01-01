//! The connection thread's side of MLX's memory, through its `abi.Admission` table: the context a model advertises
//! and the admission guard that refuses, by name and with its numbers, a prompt that does not fit.

const std = @import("std");
const abi = @import("../../abi/engine.zig");
const model_mod = @import("../../sdk/config/model.zig");
const KVQuantConfig = @import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const ablation_req = @import("../../sdk/request/ablation.zig");
const LoadedModel = @import("../registry/registry.zig").LoadedModel;
const Conn = @import("../http/conn.zig").Conn;
const errors = @import("../http/errors.zig");
const sendAnthropicErrorWithReason = @import("server_root").http_routes.anthropic_api.sendAnthropicErrorWithReason;

const ModelConfig = model_mod.ModelConfig;
const mlx_engine = @import("../engines/mlx.zig");

fn table() *const @import("../../abi/engine.zig").Admission {
    return mlx_engine.api().admission;
}

pub fn getEffectiveContextLength(config: *const ModelConfig) u32 {
    return table().context(config);
}

/// The largest context that fits right now, before the advertised one's headroom (`/props`).
pub fn computeMaxSafeContext(config: *const ModelConfig) u32 {
    return table().max_safe_context(config);
}

/// The hot prefix cache's resolved byte budget; 0 = none.
pub fn resolvedPrefixCacheMem() u64 {
    return table().cache_budget();
}

/// Whether the MLX-prefill attention-memory preflight applies to a request.
/// The guard (`checkAttentionMemory`) models the MLX
/// transformer's per-token working set. Engines beside MLX NEVER take that
/// path — they own their KV *outside* MLX — so the estimate is fiction for
/// them, read off a stub `ModelConfig`. Skip the memory guard whenever an
/// embedded engine will serve; the context-length guard still bounds the
/// prompt against the engine's own session ctx.
pub fn mlxMemoryGuardApplies(engine_backed: bool) bool {
    return !engine_backed;
}

pub fn checkAttentionMemory(allocator: std.mem.Allocator, stream: *Conn, prompt_ids: []const u32, max_tokens: u32, config: *const ModelConfig, is_anthropic: bool, kv_override: ?KVQuantConfig, lm: *const LoadedModel, enable_mtp: bool, media_bytes: u64) !bool {
    if (!mlxMemoryGuardApplies(lm.engineBacked())) return true;
    const kv_bits: u8 = if (kv_override) |kv| (if (kv.isSym8()) @as(u8, 9) else if (kv.isQuant()) kv.bits else 0) else abi.kv_configured;
    var bill: abi.Bill = .{};
    // The request's ablation tables are memory beside the prompt, as its media rows are.
    const extra = media_bytes +| ablation_req.billBytes(stream.ablation, config.dist_tensor_slots);
    if (table().admit(config, .of(lm.id), .of(prompt_ids), max_tokens, kv_bits, enable_mtp, extra, &bill)) return true;
    // A refusal quotes the numbers it compared, hot cache included; everything the cache holds
    // is evictable here by construction (the withheld case took the deferral arm).
    const msg = try errors.memoryRefusalMessage(allocator, prompt_ids.len, bill.needed / (1024 * 1024), bill.available / (1024 * 1024), bill);
    defer allocator.free(msg);
    errors.countRejected();
    if (is_anthropic) {
        try sendAnthropicErrorWithReason(allocator, stream, "invalid_request_error", msg, 400, errors.MEMORY_REFUSAL_REASON);
    } else {
        try errors.sendErrorResponseWithReason(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400, errors.MEMORY_REFUSAL_REASON);
    }
    return false;
}

// ── tests

test "mlxMemoryGuardApplies: engine-backed models (llama/ANE) skip the MLX-prefill memory guard" {
    const t = std.testing;
    // MLX model — the guard applies (real per-token working set).
    try t.expect(mlxMemoryGuardApplies(false));
    // No engine-backed model prefills in MLX: its stub config's geometry is no bill.
    try t.expect(!mlxMemoryGuardApplies(true));
}
