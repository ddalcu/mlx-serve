//! Tests for the specYieldTick re-arm path in `prefill_interleave.zig` (a
//! DFlash slot that yielded to company re-seeds its draft window once solo).

const std = @import("std");
const testing = std.testing;

const transformer_mod = @import("transformer.zig");
const generate_mod = @import("generate.zig");
const model_mod = @import("../../sdk/config/model.zig");
const Slot = @import("slot.zig").Slot;
const model_registry_mod = @import("../../host/registry/registry.zig");
const dflash_mod = @import("spec/dflash/dflash.zig");
const specYieldTick = @import("prefill_interleave.zig").specYieldTick;

test "specYieldTick: a company-yielded DFlash slot re-arms on a fresh window once solo" {
    // A sparse target yields to ANY company: two ticks beside a sibling disable DFlash.
    var cfg = std.mem.zeroes(model_mod.ModelConfig);
    cfg.num_experts = 8;
    var model: model_registry_mod.LoadedModel = undefined;
    model.transformer = null;
    model.config = &cfg;
    var xfm: transformer_mod.Transformer = undefined;
    xfm.plugin = null;
    xfm.moe_layers = null;
    var dmodel: dflash_mod.DflashModel = undefined;
    dmodel.config = std.mem.zeroes(dflash_mod.DflashConfig);
    dmodel.config.num_hidden_layers = 5;
    var cache = try transformer_mod.KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.step = 5000;
    var moe_off: usize = 0;
    var gen: generate_mod.Generator = undefined;
    gen.mtp = null;
    gen.drafter = null;
    gen.pld_enabled = false;
    gen.dspark_enabled = false;
    gen.dflash = &dmodel;
    gen.dflash_ctx = try dflash_mod.DflashCtx.init(testing.allocator, &dmodel, 0);
    gen.dflash_pending = .empty;
    gen.dflash_pending_rounds = 0;
    gen.dflash_pending_rows = 0;
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;
    gen.xfm = &xfm;
    gen.ctx = .{
        .cache = &cache,
        .moe_seq_offset = &moe_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    var slot: Slot = undefined;
    slot.legacy_gen = gen;
    slot.model = &model;
    slot.enable_drafter = true;
    slot.enable_mtp = false;
    slot.enable_pld = false;
    slot.company_ticks = 0;
    slot.allocator = testing.allocator;
    defer if (slot.legacy_gen.?.dflash_ctx) |*d| d.deinit();
    var sibling: Slot = undefined;
    sibling.legacy_gen = null;
    sibling.model = &model;

    var pair = [_]*Slot{ &slot, &sibling };
    specYieldTick(&pair, .main);
    try testing.expect(!slot.legacy_gen.?.spec_disabled_runtime);
    try testing.expectEqual(@as(u8, 1), slot.company_ticks);
    specYieldTick(&pair, .main);
    try testing.expect(slot.legacy_gen.?.spec_disabled_runtime);
    try testing.expectEqual(generate_mod.SpecDisableReason.company, slot.legacy_gen.?.spec_disable_reason);

    // Company leaves: the stale window re-seeds at the live position, drafting resumes.
    var solo = [_]*Slot{&slot};
    specYieldTick(&solo, .main);
    try testing.expect(!slot.legacy_gen.?.spec_disabled_runtime);
    try testing.expectEqual(generate_mod.SpecDisableReason.none, slot.legacy_gen.?.spec_disable_reason);
    try testing.expectEqual(@as(u8, 0), slot.company_ticks);
    try testing.expectEqual(cache.step, slot.legacy_gen.?.dflash_ctx.?.base_pos);
    try testing.expectEqual(cache.step, slot.legacy_gen.?.dflash_ctx.?.absLen());

    // Still-yielding company, a non-company reason and a non-DFlash mode all stay disabled.
    slot.legacy_gen.?.spec_disabled_runtime = true;
    slot.legacy_gen.?.spec_disable_reason = .company;
    specYieldTick(&pair, .main);
    try testing.expect(slot.legacy_gen.?.spec_disabled_runtime);
    slot.legacy_gen.?.spec_disable_reason = .acceptance;
    specYieldTick(&solo, .main);
    try testing.expect(slot.legacy_gen.?.spec_disabled_runtime);
    slot.legacy_gen.?.spec_disable_reason = .company;
    slot.legacy_gen.?.dflash = null;
    slot.legacy_gen.?.pld_enabled = true;
    slot.enable_drafter = false;
    slot.enable_pld = true;
    specYieldTick(&solo, .main);
    try testing.expect(slot.legacy_gen.?.spec_disabled_runtime);
}
