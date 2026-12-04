//! MLX's `abi.Admission` table: the context a model advertises and the admission guard, over `admission/`. `model` is
//! the model's `ModelConfig`.

const abi = @import("../../abi/engine.zig");
const ModelConfig = @import("../../sdk/config/model.zig").ModelConfig;
const KVQuantConfig = @import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const context = @import("admission/context.zig");
const admit_mod = @import("admission/admit.zig");
const resolvedPrefixCacheMem = @import("admission/hot_cache_plan.zig").resolvedPrefixCacheMem;
const port = @import("admission/port.zig");

pub const table: abi.Admission = .{
    .context = contextOf,
    .pin_context = pinContext,
    .max_safe_context = maxSafeContext,
    .cache_budget = cacheBudget,
    .admit = admit,
    .import_fits = importFits,
    .registry_gate = @import("admission/engine_hooks.zig").registryGate,
    .job_room = @import("admission/engine_hooks.zig").jobRoom,
};

fn config(model: *const anyopaque) *const ModelConfig {
    return @ptrCast(@alignCast(model));
}

fn contextOf(model: *const anyopaque) callconv(.c) u32 {
    return context.getEffectiveContextLength(config(model));
}

/// The v1 slot kept for the layout: the record decides before ready, so nothing is left to freeze.
fn pinContext(model: *anyopaque, _: bool) callconv(.c) u32 {
    return contextOf(model);
}

fn maxSafeContext(model: *const anyopaque) callconv(.c) u32 {
    return context.computeMaxSafeContext(config(model));
}

fn cacheBudget() callconv(.c) u64 {
    return resolvedPrefixCacheMem();
}

fn admit(model: *const anyopaque, keep: abi.Str, prompt: abi.Span(u32), max_tokens: u32, kv_bits: u8, mtp: bool, media_bytes: u64, out: *abi.Bill) callconv(.c) bool {
    const kv: ?KVQuantConfig = switch (kv_bits) {
        abi.kv_configured => null,
        0 => .dense,
        else => .affine(kv_bits),
    };
    return admit_mod.admitPrompt(config(model), abi.items(u8, keep), abi.items(u32, prompt), max_tokens, kv, mtp, media_bytes, out);
}

/// The connection thread's pre-check of a peer import: alone, against the live room less other transfers, plus the hot
/// cache the inference thread may give back.
fn importFits(model: *const anyopaque, peak: u64, other_reserved: u64, reclaimable: u64) callconv(.c) bool {
    const Upload = struct {
        cfg: *const ModelConfig,
        peak: u64,
        other_reserved: u64,
        reclaimable: u64,
        fn fits(ctx: *anyopaque) bool {
            const u: *@This() = @ptrCast(@alignCast(ctx));
            const active = port.active(.chunk_room);
            const headroom = port.reading(.chunk_room, .live, u.cfg, active) -| active -| u.other_reserved;
            return u.peak <= headroom +| u.reclaimable;
        }
    };
    var upload: Upload = .{ .cfg = config(model), .peak = peak, .other_reserved = other_reserved, .reclaimable = reclaimable };
    return port.alone(.peer_import_upload, &.{ .ctx = &upload, .fits = Upload.fits });
}
