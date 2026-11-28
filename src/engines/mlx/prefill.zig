//! Prefill of one slot.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const transformer_mod = @import("transformer.zig");
const generate_mod = @import("generate.zig");
const gen_mod = @import("../../host/media_jobs/gen.zig");
const model_mod = @import("../../sdk/config/model.zig");
const prefix_cache_mod = @import("cache/prefix_cache.zig");
const restore_dump = @import("cache/restore_dump.zig");
const kv_disk_cache = @import("cache/ssd/disk_tier.zig");
const log = @import("../../sdk/util/log.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const plugin_driver = @import("plugin/driver.zig");
const plugin_abi = @import("../../abi/plugin.zig");
const plugin_settle = @import("plugin/settle.zig");
const Transformer = transformer_mod.Transformer;
const KVCache = transformer_mod.KVCache;
const Generator = generate_mod.Generator;
const dflash_mod = @import("spec/dflash/dflash.zig");
const testing = std.testing;

const publishHotCacheResidency = @import("cache/budget.zig").publishHotCacheResidency;
const prefillDecodeShare = @import("prefill_interleave.zig").prefillDecodeShare;
const InterleaveCtx = @import("prefill_interleave.zig").InterleaveCtx;
const companyPrefillChunk = @import("prefill_interleave.zig").companyPrefillChunk;
const promptLogprobsWidthCap = @import("prefill_interleave.zig").promptLogprobsWidthCap;
const decodeShareAdmissionCap = @import("prefill_interleave.zig").decodeShareAdmissionCap;
const resetRestoredSlot = @import("prefill_interleave.zig").resetRestoredSlot;
const prefillWriteThroughCb = @import("prefill_interleave.zig").prefillWriteThroughCb;
const WriteThroughCtx = @import("prefill_interleave.zig").WriteThroughCtx;
const writeThroughArmed = @import("prefill_interleave.zig").writeThroughArmed;
const ChunkWidthCtx = @import("prefill_interleave.zig").ChunkWidthCtx;
const chunkWidenConfirmCb = @import("prefill_interleave.zig").chunkWidenConfirmCb;
const chunkWidthCb = @import("prefill_interleave.zig").chunkWidthCb;
const interleaveIdleCb = @import("prefill_interleave.zig").interleaveIdleCb;
const interleaveDecodeTickCb = @import("prefill_interleave.zig").interleaveDecodeTickCb;
const Scheduler = @import("scheduler.zig").Scheduler;
const adaptiveChunkWidthFor = @import("scheduler/params.zig").adaptiveChunkWidthFor;
const Slot = @import("slot.zig").Slot;
const dflashGateMinimum = @import("spec/dflash_gate.zig").dflashGateMinimum;
const specInitWiring = @import("spec/wiring.zig").specInitWiring;
const slotSpec = @import("spec/wiring.zig").slotSpec;
const publishLiveKvResidency = @import("step.zig").publishLiveKvResidency;
const scheduler_mod = @import("scheduler.zig");
const intree = @import("plugin/intree.zig");
const reserve_live = @import("admission/reserve_live.zig");
const price_mod = @import("admission/price.zig");
const entries_mod = @import("admission/entries.zig");

fn beginModulePrompt(slot: *Slot, binding: prefix_cache_mod.ModuleBinding, n: usize) !void {
    const id = plugin_settle.slotId(slot.model.transformer.?.plugin.?, &slot.ctx);
    const capture = if (slot.prefix_cache) |hc| hc.ram_enabled and hc.max_entries > 0 else false;
    const v = plugin_driver.auxBeginPrompt(binding.xfm, id, slot.full_prompt, slot.vision_embeddings, n, capture);
    if (!v.isOk()) {
        log.err("[hot-cache] module prompt setup failed: {s}\n", .{v.why.slice()});
        return error.PluginForwardFailed;
    }
    // A priced plugin that keeps its own KV holds the rows the engine priced for this request.
    if (slot.model.config) |cfg| if (cfg.pricesRequest() and cfg.plugin.?.parsed.caps.owns_decode_state) {
        const price = @import("admission/price.zig");
        const cap = price.capacityOf(price.priceInputs(cfg, .{ .seq = slot.full_prompt.len, .max_tokens = slot.max_tokens }));
        // What the plugin allocates for the slot is the slot's for good: its keep account records it.
        const keep_scope = @import("admission/steps.zig").enterKeepOf(slot);
        defer keep_scope.leave();
        const r = plugin_driver.auxReserve(binding.xfm, id, cap);
        if (!r.isOk()) {
            log.err("[admission] module KV reserve of {d} rows failed: {s}\n", .{ cap, r.why.slice() });
            return error.PluginForwardFailed;
        }
        slot.module_kv_cap = cap;
    };
    slot.cache.step = n;
    slot.moe_seq_offset = n;
}

fn restoreModulePrompt(sch: *Scheduler, slot: *Slot, binding: prefix_cache_mod.ModuleBinding) !usize {
    const id = plugin_settle.slotId(slot.model.transformer.?.plugin.?, &slot.ctx);
    var selected = modulePromptMatch(slot, binding, true);
    var n = if (selected) |match| restoreModuleMatch(slot, binding, match, id) else 0;
    // The plugin holds no such cut: what an entry restores whole.
    if (n == 0) if (selected) |match| if (match.cut > 0) {
        selected = modulePromptMatch(slot, binding, false);
        n = if (selected) |whole| restoreModuleMatch(slot, binding, whole, id) else 0;
    };
    slot.cached_tokens = 0;
    slot.restored_entry = 0;
    const had_error = mlx.errorPending();
    beginModulePrompt(slot, binding, n) catch |err| {
        if (n == 0) return err;
        mlx.dropLatchedErrorUnless(had_error);
        if (selected) |match| if (match.source == .disk) slot.prefix_cache.?.disk.?.retireModule(match.disk_id);
        n = 0;
        try beginModulePrompt(slot, binding, 0);
    };
    if (n > 0) if (selected) |match| {
        // The slot's state shares the entry's buffers until its first write copies them: a loan (PC05).
        if (match.source == .ram) entries_mod.loanToSlot(sch, slot, slot.prefix_cache.?.entryAccount(match.entry_id));
        log.info("[hot-cache] module restored source={s} id={d} position={d}{s}\n", .{ @tagName(match.source), if (match.source == .ram) match.entry_id else match.disk_id, n, if (match.cut > 0) " (cut from a longer entry)" else "" });
    };
    return n;
}

fn modulePromptMatch(slot: *Slot, binding: prefix_cache_mod.ModuleBinding, cuts: bool) ?prefix_cache_mod.ModuleMatch {
    if (slot.skip_prefix_cache) return null;
    const hc = slot.prefix_cache orelse return null;
    if (!hc.ram_enabled or hc.max_entries == 0) return null;
    if (!cuts) return hc.findWholeModuleMatch(binding, slot.full_prompt, slot.has_tools, slot.media, slot.vision_embeddings, slot.cache.config);
    return hc.findModuleMatch(binding, slot.full_prompt, slot.has_tools, slot.media, slot.vision_embeddings, slot.cache.config);
}

fn restoreModuleMatch(slot: *Slot, binding: prefix_cache_mod.ModuleBinding, match: prefix_cache_mod.ModuleMatch, id: u32) usize {
    if (match.source == .ram and match.cut > 0) return slot.prefix_cache.?.restoreModuleCut(binding, match.entry_id, id, match.cut);
    if (match.source == .ram) return slot.prefix_cache.?.restoreModule(binding, match.entry_id, id);
    const restored = restoreDiskModule(slot, binding, match, id) catch |err| {
        log.warn("[disk-cache] module import id={d} failed: {s}; prefilling cold\n", .{ match.disk_id, @errorName(err) });
        return 0;
    };
    return if (restored) match.n else 0;
}

/// Plan before loading any part; the import's peak was counted in the slot's one check (`diskModulePeak`), before any
/// restore. Keep all inputs private until exact restore and prompt setup succeed.
fn restoreDiskModule(slot: *Slot, binding: prefix_cache_mod.ModuleBinding, match: prefix_cache_mod.ModuleMatch, id: u32) !bool {
    const hc = slot.prefix_cache orelse return false;
    const d = if (hc.disk) |*disk| disk else return false;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    errdefer d.retireModule(match.disk_id);
    const header = try d.readModuleHeader(match.disk_id);
    defer d.allocator.free(header);
    var peak: u64 = 0;
    if (!plugin_driver.auxImportPlan(binding.xfm, header, &peak).isOk()) return error.ModuleImportPlanFailed;
    const inventory = d.moduleInventory(match.disk_id) orelse return false;
    _ = try moduleImportPeak(peak, inventory);
    try importModuleSnapshot(slot, binding, match, id, d, header);
    return true;
}

/// The peak a disk import of `match` allocates, from the plugin's plan and the parts' inventory, read without loading
/// any part. 0 when the plan or the inventory is missing: the import then fails before it allocates.
fn diskModulePeak(slot: *Slot, binding: prefix_cache_mod.ModuleBinding, match: prefix_cache_mod.ModuleMatch) u64 {
    const hc = slot.prefix_cache orelse return 0;
    const d = if (hc.disk) |*disk| disk else return 0;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    const header = d.readModuleHeader(match.disk_id) catch return 0;
    defer d.allocator.free(header);
    var peak: u64 = 0;
    if (!plugin_driver.auxImportPlan(binding.xfm, header, &peak).isOk()) return 0;
    const inventory = d.moduleInventory(match.disk_id) orelse return 0;
    return moduleImportPeak(peak, inventory) catch 0;
}

/// What the slot's restore adds to its price, from its plan (`HotPrefixCache.planRestore`), chosen once before the
/// price (PC22). A RAM share prices the slot cold: its first write copies each shared buffer, and the slot's loan keeps
/// the entry from giving credit meanwhile. A checkout moves the entry's KV into the slot, so the slot claims only the
/// capacity beyond those bytes (`moved`, taken off its persistent class; the move brings them back held) plus one old
/// layer beside its replacement while that layer grows (`warm_grow`, A09, PC20). An SSD restore peaks at about twice
/// the matched KV and, for a hybrid record, the checkpoint and the overlay it loads beside the live state (PC23). A
/// plugin's RAM restore peaks at `AuxHooks.restore_peak`, its SSD import at its plan.
const RestoreTerms = struct {
    plan: prefix_cache_mod.RestorePlan = .{},
    restore: u64 = 0,
    warm_grow: u64 = 0,
    moved: u64 = 0,
};

fn restoreTermsFor(slot: *Slot, binding: ?prefix_cache_mod.ModuleBinding) RestoreTerms {
    if (slot.skip_prefix_cache) return .{};
    const hc = slot.prefix_cache orelse return .{};
    if (binding) |b| {
        const match = modulePromptMatch(slot, b, true) orelse return .{};
        return switch (match.source) {
            .ram => .{
                .plan = .{ .source = .ram, .rows = match.n, .entry_id = match.entry_id, .entry = hc.entryAccount(match.entry_id) },
                .restore = hc.moduleRestorePeak(b, match),
            },
            .disk => .{ .plan = .{ .source = .disk, .rows = match.n, .disk_id = match.disk_id }, .restore = diskModulePeak(slot, b, match) },
        };
    }
    if (slot.cache_variant != 0) return .{};
    const plan = hc.planRestore(slot.full_prompt, slot.has_tools, slot.media, slot.cache.config, slot.ssm_entries != null, true);
    var t: RestoreTerms = .{ .plan = plan };
    switch (plan.source) {
        .none => {},
        .ram => if (plan.checkout) {
            t.moved = plan.checkout_bytes;
            t.warm_grow = plan.checkout_layer;
        },
        .disk => {
            const cfg = slot.model.config orelse return t;
            const per_token: u64 = if (cfg.pricesRequest()) 0 else cfg.kvBytesPerToken();
            t.restore = price_mod.restoreTransient(cfg, price_mod.kvBitsOf(slot.cache.config), plan.rows, per_token) +| plan.hybrid_extra;
        },
    }
    return t;
}

/// The slot's price now: its cold terms at the width it runs, with its restore's (`restoreTermsFor`). Sets the width
/// the record prices (`admitted_chunk`) and the restore plan the lookup then follows.
/// The claim of each width of the slot's prompt ladder, widest first, from the facts now: the price at that width, the
/// restore's terms as the restore is planned (its transient, a checkout's new capacity, the moved bytes credited), and
/// the request's media rows beside the chunk. Each width's chunk goes to `slot.width_chunks`. 0 = no hook (nothing
/// checked). An unpriced model whose estimate is empty reserves nothing for real bytes: refused by name.
fn slotWidths(slot: *Slot, out: *[8]reserve_live.Terms) !usize {
    const cfg = slot.model.config orelse return 0;
    var ladder: [8]scheduler_mod.AdmitTerms = undefined;
    const spec = slotSpec(slot);
    const n: usize = if (scheduler_mod.prefill_admission_ladder) |ladder_fn|
        ladder_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, spec, &ladder)
    else if (scheduler_mod.prefill_admission_terms) |terms_fn| blk: {
        ladder[0] = terms_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, spec);
        break :blk 1;
    } else return 0;
    if (n == 0) return 0;
    if (@import("admission/prefill_chunk.zig").unpricedEstimateEmpty(cfg)) {
        log.err("[admission] {s}: the model's estimate is empty (no bytes a token, none a slot), so its requests reserve nothing; refused\n", .{cfg.model_type});
        return error.PrefillDoesNotFit;
    }
    const binding = prefix_cache_mod.ModuleBinding.forVariant(slot.model.transformer.?, slot.cache_variant);
    const rt = restoreTermsFor(slot, binding);
    const media: u64 = if (slot.vision_embeddings) |v| @import("../../sdk/kv/cache.zig").bufferBytes(v) else 0;
    @import("admission/steps.zig").widthClaims(ladder[0..n], rt.restore, media, out[0..n]);
    for (out[0..n], ladder[0..n], 0..) |*w, l, i| {
        w.prompt +|= rt.warm_grow;
        w.persistent -|= rt.moved;
        slot.width_chunks[i] = l.chunk;
    }
    slot.restore_plan = rt.plan;
    return n;
}

/// The slot's claim at its grant, under `queue_mu`: the widest width that fits from the facts then.
fn slotTermsNow(slot: *Slot, rs: *@import("admission/reserve.zig").Reserve) ?reserve_live.Terms {
    var widths: [8]reserve_live.Terms = undefined;
    const n = slotWidths(slot, &widths) catch return null;
    if (n == 0) return null;
    const pick = @import("admission/steps.zig").pickWidth(rs, &slot.rec, widths[0..n]);
    slot.admitted_chunk = slot.width_chunks[pick];
    return widths[pick];
}

/// A waiting prompt is priced again at its grant, from the hot cache as it is then (A17, PC27); at that decision it
/// holds the entry it will restore only while it heads the new-work queue (D8). Runs under `queue_mu`.
const SlotPricer = struct {
    fn price(ctx: ?*anyopaque) reserve_live.Terms {
        const slot: *Slot = @ptrCast(@alignCast(ctx.?));
        const p = slot.admission_sch orelse return .{};
        const sch: *Scheduler = @ptrCast(@alignCast(p));
        const rs = reserve_live.of(sch) orelse return .{};
        const add = slotTermsNow(slot, rs) orelse return .{};
        const head = rs.new_work.head == &slot.rec;
        entries_mod.holdForLocked(rs, slot, if (head) slot.restore_plan.entry else .none);
        return add;
    }
};

/// The memory a slot gives back before it waits, once (D14): the vision encoder's cached embeddings (a miss costs one
/// encode) and a resident media pack (its next request reloads it).
const GiveBack = struct {
    slot: *Slot,

    fn run(ctx: ?*anyopaque) bool {
        const self: *@This() = @ptrCast(@alignCast(ctx.?));
        self.slot.gave_back = true;
        var freed = false;
        if (self.slot.model.vision_encoder) |ve| if (ve.emb_cache.bytes > 0) {
            log.info("[scheduler] prefill does not fit: dropping {d}MB of cached media embeddings\n", .{ve.emb_cache.bytes / (1024 * 1024)});
            ve.emb_cache.clear();
            freed = true;
        };
        if (gen_mod.releaseMediaResidency() > 0) {
            log.info("[scheduler] prefill does not fit: released the resident media cache\n", .{});
            freed = true;
        }
        return freed;
    }
};

/// PURE: the width a prefill runs at after its re-ask: never wider than the width the slot's record priced
/// (`admitted`, 0 = unchecked), whose working set is all that is reserved; a narrower re-ask stands.
pub fn pricedWidth(reasked: u32, admitted: u32) u32 {
    return if (admitted > 0 and reasked > admitted) admitted else reasked;
}

/// The one check, before any restore (`admission/reserve.zig`): the slot's cold price (no matched rows, no checkout)
/// plus its restore's transient. A slot that waits restores and allocates nothing until its grant; one that cannot fit
/// even alone is refused by name. A slot already admitted (the QSA-gap retry) is not checked again.
fn checkSlotMemory(sch: *Scheduler, slot: *Slot, binding: ?prefix_cache_mod.ModuleBinding, spec: scheduler_mod.AdmitSpec) !void {
    _ = binding;
    if (reserve_live.of(sch) == null) return;
    if (slot.rec.phase != .idle and !slot.rec.token.live()) return;
    const cfg = slot.model.config orelse return;
    // A granted prompt runs on the terms its grant priced, and restores as that price planned.
    const add = if (slot.rec.token.live()) reserve_live.Terms{} else blk: {
        var widths: [8]reserve_live.Terms = undefined;
        const n = try slotWidths(slot, &widths);
        if (n == 0) return;
        // The widest width that fits now; the load-time pin is only a ceiling.
        const pick = @import("admission/steps.zig").pickWidthNow(sch, &slot.rec, widths[0..n]);
        slot.admitted_chunk = slot.width_chunks[pick];
        break :blk widths[pick];
    };
    // The prompt under check holds the entry it will restore: the give-back of its own check cannot take it (D8).
    if (!slot.rec.token.live()) entries_mod.holdFor(sch, slot, slot.restore_plan.entry);
    slot.admission_sch = sch;
    var give_back: GiveBack = .{ .slot = slot };
    const steps: reserve_live.GiveBack = if (slot.gave_back) .{} else .{ .ctx = &give_back, .run = GiveBack.run };
    const pricer: @import("admission/reserve.zig").Pricer = .{ .ctx = slot, .price = SlotPricer.price };
    switch (reserve_live.startOrWaitPriced(sch, &slot.rec, add, pricer, .prompt, slot.full_prompt.len, steps)) {
        .started => slot.memory_hold_logged = false,
        .waiting => {
            // Behind the head of the queue it holds nothing (D8); the pricer holds again when it heads it.
            {
                sch.queue_mu.lockUncancelable(sch.io);
                defer sch.queue_mu.unlock(sch.io);
                const rs = reserve_live.of(sch).?;
                if (rs.new_work.head != &slot.rec) entries_mod.holdForLocked(rs, slot, .none);
            }
            slot.gave_back = true;
            if (!slot.memory_hold_logged) {
                slot.memory_hold_logged = true;
                log.info("[admission] held: {d} tokens wait for {d} MB beside the other records; restoring nothing until the grant\n", .{ slot.full_prompt.len, (add.at(.prompt)) >> 20 });
            }
            return error.HeldForMemory;
        },
        .refused => {
            entries_mod.holdFor(sch, slot, .none);
            log.warn("[scheduler] prefill refused: {d} tokens do not fit even with an empty hot cache\n", .{slot.full_prompt.len});
            if (scheduler_mod.prefill_admission_refused_log) |report_fn| {
                slot.refused_bill = report_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, 0, 0, false, spec);
            }
            // Not `error.OutOfMemory` (the MLX latch's name, a 503): this is a request the machine cannot hold, a
            // named 400.
            return error.PrefillDoesNotFit;
        },
    }
}

/// A matching inventory uses the planner's full peak; a mismatching one must be rejected
/// before destination allocation. Bound its loader overlap, maps and header/name copies too.
fn moduleImportPeak(planned: u64, inventory: []const kv_disk_cache.module_record.Tensor) !u64 {
    var loaded: u64 = 0;
    for (inventory) |tensor| loaded = try std.math.add(u64, loaded, tensor.bytes);
    const host = try std.math.add(u64, 4 * kv_disk_cache.module_record.MAX_ENVELOPE_BYTES, try std.math.mul(u64, inventory.len, 4096));
    const load_peak = try std.math.add(u64, host, try std.math.mul(u64, loaded, 3));
    return @max(planned, load_peak);
}

fn importModuleSnapshot(slot: *Slot, binding: prefix_cache_mod.ModuleBinding, match: prefix_cache_mod.ModuleMatch, id: u32, d: *kv_disk_cache.DiskTier, header: []const u8) !void {
    // Admission can evict and swap-remove disk entries. Re-find the immutable ID.
    var arrays = try d.loadModuleParts(match.disk_id);
    defer d.freeNamed(&arrays);
    const tensors = try d.allocator.alloc(plugin_abi.AuxTensor, arrays.items.len);
    defer d.allocator.free(tensors);
    for (arrays.items, tensors) |array, *tensor| tensor.* = .{ .name = .of(array.key), .array = .{ .ctx = array.arr.ctx } };
    var snapshot: plugin_abi.Handle = null;
    defer plugin_driver.auxFree(binding.xfm, snapshot);
    const ids = slot.full_prompt[0..match.n];
    if (!plugin_driver.auxImportArrays(binding.xfm, ids, header, tensors, &snapshot).isOk()) return error.ModuleImportFailed;
    var info: plugin_abi.AuxSnapshotInfo = .{};
    if (!plugin_driver.auxDescribe(binding.xfm, snapshot, &info).isOk()) return error.ModuleImportDescriptionFailed;
    if (info.n != match.n or prefix_cache_mod.variantKey(info.prefix_key, binding.variant) != match.prefix_key or !std.mem.eql(u32, info.ids.slice(), ids)) return error.ModuleImportIdentityMismatch;
    if (!plugin_driver.auxRestoreAt(binding.xfm, id, snapshot, match.n).isOk()) return error.ModuleRestoreFailed;
}

/// The prompt takes the hot cache's spelling of its earlier answers (`HotPrefixCache.respellPrompt`); a prompt that
/// grows gives the growth back from `max_tokens` at the context's edge. Never for a greedy or seeded request, which
/// takes nothing an earlier request left.
fn respellPrompt(slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache, xfm: *Transformer) bool {
    const tok = slot.model.tokenizer orelse return false;
    const p = (hc.respellPrompt(slot.allocator, slot.full_prompt, slot.media, slot.has_tools, slot.cache.config, tok) catch null) orelse return false;
    // Admission billed the prompt as sent plus `max_tokens` and checked the context: the respelling stays inside both.
    const billed = slot.full_prompt.len + slot.max_tokens;
    const context: usize = @import("admission/context.zig").getEffectiveContextLength(&xfm.config);
    if (p.ids.len >= @min(billed, context)) {
        slot.allocator.free(p.ids);
        slot.allocator.free(p.media);
        return false;
    }
    log.info("  [hot-cache] respelled the prompt as the cache spells its answers ({d} -> {d} tokens)\n", .{ slot.full_prompt.len, p.ids.len });
    slot.allocator.free(slot.full_prompt);
    slot.allocator.free(slot.media);
    slot.full_prompt = p.ids;
    slot.media = p.media;
    slot.max_tokens = @intCast(@min(slot.max_tokens, billed - p.ids.len, context - p.ids.len));
    return true;
}

pub fn runPrefill(sch: *Scheduler, slot: *Slot) !void {
    // Mark the phase for the whole of prefill, and clear both signals on EVERY
    // exit path (success, cancel, error). `requests_prefilling` flips at entry
    // so the panel isn't blind until the first chunk lands; the chunk loop in
    // generate.zig stores absolute progress into `inflight_prefill_tokens`.
    //
    // Gated on `--metrics`, per the observability contract: when it's off the
    // prefill path executes NO extra instruction at all (the chunk loop's hook
    // is null too — see the `prefill_progress` option below).
    const observe = sch.metrics != null;
    if (observe) {
        _ = sch.requests_prefilling.fetchAdd(1, .monotonic);
        const module_bytes = @import("cache/budget.zig").moduleStateBytes(sch);
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        publishLiveKvResidency(sch, slot, module_bytes);
    }
    // The progress gauges are the outer prefill's while a request admitted at its boundary runs.
    const publish_progress = observe and sch.boundary_depth == 0;
    defer if (observe) {
        _ = sch.requests_prefilling.fetchSub(1, .monotonic);
        if (publish_progress) {
            sch.inflight_prefill_tokens.store(0, .monotonic);
            sch.inflight_prefill_expected.store(0, .monotonic);
        }
    };

    const sampling = slot.sampling;
    // Refresh ctx in case slot was relocated (paranoia — slot is heap so no,
    // but cheap).
    slot.ctx.cache = &slot.cache;
    slot.ctx.moe_seq_offset = &slot.moe_seq_offset;
    slot.ctx.ssm_entries = slot.ssm_entries;
    slot.ctx.vision_embeddings = slot.vision_embeddings;
    slot.ctx.mrope_pos = slot.mrope_pos;
    slot.ctx.mrope_total = slot.mrope_total;
    slot.ctx.mrope_delta = slot.mrope_delta;
    slot.ctx.capture_hidden = null;
    slot.ctx.kv_attn_fused = slot.kv_attn_fused;
    if (slot.model.transformer) |xfm| try xfm.ssmGroupRelease(&slot.ctx);

    // deepseek_v4: PLD/drafter/qwen-MTP verify passes through forwardWith
    // would APPEND draft tokens to module-owned state and corrupt every later
    // step, so their handles stay off here. The request's spec INTENT is
    // passed through anyway (as pld_enabled) so the Generator chokepoint —
    // the single authority since the DSpark port — can arm dsv4's OWN draft
    // mode (stage-bearing checkpoint + clean-greedy request) or zero
    // everything. skip_lazy_preforward deliberately ignores the intent bit:
    // a non-armed dsv4 request keeps today's synchronous-t1 serial init.
    // A module-owned arch that CAN rewind (`moduleStateSpecRollback`) may run
    // its own MTP head; PLD/drafter stay off there for the reasons in
    // `specInitWiring`. DSpark rides the MTP flag alone (the
    // "model's native head" semantics): the server defaults enable_mtp ON for a
    // stage-bearing dsv4, the n-gram prompt gate never touches it, and
    // enable_mtp:false opts out.
    // Module CLASS (owned or shared-readonly), not ownership alone: qwen4
    // batches its plain slots but its spec wiring stays the module one.
    const owns_module_state = slot.model.transformer != null and
        slot.model.transformer.?.moduleSpecWiring();
    const has_native_draft = slot.model.transformer != null and
        (intree.dsv4(slot.model.transformer.?) != null or intree.dsv41(slot.model.transformer.?) != null or plugin_driver.nativeDrafter(slot.model.transformer.?) != null);
    const module_spec_rollback = slot.model.transformer != null and
        slot.model.transformer.?.moduleStateSpecRollback();
    const wiring = specInitWiring(
        owns_module_state,
        module_spec_rollback,
        has_native_draft,
        slot.enable_mtp,
        slot.mtp != null,
        slot.enable_drafter,
        slot.drafter != null,
        slot.dflash != null,
        slot.enable_pld,
    );
    // The price reads the one spec path over the model's facts; the wiring above arms at most that.
    const admit_spec = slotSpec(slot);
    const use_mtp = wiring.use_mtp;
    const use_drafter = wiring.use_drafter;
    const use_dflash = wiring.use_dflash;
    const use_pld = wiring.use_pld;
    const dsv4_spec_intent = wiring.native_intent;
    log.debug("[spec-wiring] mtp={} dflash={} drafter={} pld={} (slot: drafter_flag={} dflash_handle={} drafter_handle={})\n", .{
        use_mtp,             use_dflash,          use_drafter,          use_pld,
        slot.enable_drafter, slot.dflash != null, slot.drafter != null,
    });

    // Phase A6: prefill source-of-truth is `slot.full_prompt` — the conn
    // thread's `reuseKVCache` may have trimmed `slot.prompt_ids` based on
    // `xfm.cache` (the legacy global cache), but the slot has its own cache
    // which started empty. Using `slot.prompt_ids` would cause the model to
    // attend to only the trailing portion with empty cache, producing
    // garbage. Always start from the full prompt and let the hot prefix
    // cache (if configured) trim it back via the slot's own cache state.
    //
    // Vision-bearing slots: skip the hot cache altogether. Image tokens
    // have identical IDs but the underlying vision embeddings differ
    // per-request, so prefix matching would reuse stale features.
    var prefill_tokens: []const u32 = slot.full_prompt;
    var hot_matched: u32 = 0;
    // Are the restored rows the slot's own? A RAM checkout or a disk restore both credit them.
    var hot_checked_out: bool = false;
    // The DFlash assistant's context rides the prefix cache: a restore
    // forwards no trunk layers, so without it the assistant starts every
    // reused turn blind and drafts against nothing. Measured on Muse 4-bit,
    // 160-token generations: a full-prefix hit cost 92.6% -> 66.5% per-draft
    // acceptance and 80.2 -> 60.9 tok/s. Adopted by the Generator below.
    var dflash_restored: ?dflash_mod.DflashCtx = null;
    errdefer if (dflash_restored) |*dc| dc.deinit();
    // The MTP head's committed history rides the prefix cache the same way:
    // it is built from trunk hiddens, a restore forwards nothing, and a
    // blind start collapses acceptance (measured ~70 -> ~38 tok/s on warm
    // Qwen3.6-27B echo). Adopted by the Generator below.
    var mtp_restored: ?generate_mod.MtpRestored = null;
    errdefer if (mtp_restored) |*mr| mr.cache.deinit();
    // Phase D: per-slot model — pull transformer + prefix cache off the
    // slot's LoadedModel. Both stay resident for the slot's lifetime
    // because the conn thread holds a refcount on slot.model.
    const xfm_ptr: *Transformer = slot.model.transformer.?;
    const module_binding = prefix_cache_mod.ModuleBinding.forVariant(xfm_ptr, slot.cache_variant);
    // The one check, before any restore and before the plugin's prompt setup: nothing below allocates until it passes.
    try checkSlotMemory(sch, slot, module_binding, admit_spec);
    // The restore and the prompt's forwards allocate in the slot's work account; on every exit the slot's arrays move
    // to its keep account and the work account must then be empty (a synchronize point: the chunk loop ends its last
    // chunk evaluated).
    const work_scope = reserve_live.scopeWork(sch, slot);
    // The model whose forwards run, for a plugin's model-level build inside them (`Host.model_scope`).
    const model_mark = @import("admission/steps.zig").markModel(sch, slot.model);
    defer model_mark.leave();
    defer {
        const steps = @import("admission/steps.zig");
        const evaluated = steps.endPrompt(sch, slot);
        work_scope.leave();
        steps.sweep(sch, slot);
        if (evaluated) steps.syncPoint(sch, slot.rec.work, "prompt end");
    }
    // A cancelled prefill keeps its state for `finishSlot`, which commits what was forwarded and then releases it.
    var cancelled_prefill = false;
    errdefer if (module_binding != null and !cancelled_prefill) {
        @import("finish.zig").releasePluginSlot(slot);
        publishHotCacheResidency(sch);
    };
    if (module_binding) |binding| {
        hot_matched = @intCast(try restoreModulePrompt(sch, slot, binding));
        prefill_tokens = slot.full_prompt[hot_matched..];
        publishHotCacheResidency(sch);
    } else {
        // DeepSeek-V4.1 keeps its own state: a prompt that extends its last one resumes there.
        const resume_at = if (slot.ctx.ablation == null) plugin_driver.resumePrompt(xfm_ptr, &slot.ctx, slot.full_prompt, slot.vision_embeddings) else null;
        const resumed: u64 = resume_at orelse 0;
        if (resumed > 0) {
            hot_matched = @intCast(resumed);
            prefill_tokens = slot.full_prompt[resumed..];
            slot.cache.step = resumed;
            log.info("[dsv41] resumed {d} of {d} prompt tokens\n", .{ resumed, slot.full_prompt.len });
        }
    }
    if (module_binding == null) if (slot.prefix_cache) |hc| {
        if (hot_matched == 0 and !slot.sampling.repeats() and !slot.skip_prefix_cache and slot.cache_variant == 0 and slot.mrope_pos == null and respellPrompt(slot, hc, xfm_ptr))
            prefill_tokens = slot.full_prompt;
        {
            // Only build a restore target when this request will actually
            // draft — a non-dflash turn leaves the payload in the entry for
            // the next one that does.
            var dfl_target: ?dflash_mod.DflashCtx = if (use_dflash and slot.dflash != null)
                dflash_mod.DflashCtx.init(slot.allocator, slot.dflash.?, 0) catch null
            else
                null;
            errdefer if (dfl_target) |*dc| dc.deinit();
            var dfl_base: usize = 0;
            var mtp_target: ?generate_mod.MtpCacheRef = if (use_mtp and slot.mtp != null)
                slot.mtp.?.makeCache(slot.allocator) catch null
            else
                null;
            errdefer if (mtp_target) |*mc| mc.deinit();
            var mtp_base: usize = 0;
            var mtp_tail: mlx.mlx_array = .{ .ctx = null };
            defer if (mtp_tail.ctx != null) {
                _ = mlx.mlx_array_free(mtp_tail);
            };
            const mtp_kv: ?*KVCache = if (mtp_target) |*mc| mc.kv() else null;
            // qwen4_exp: the head's QSA half travels with its KV; adoption is all-or-nothing.
            const mtp_head = if (mtp_target) |*mc| mc.head() else null;
            // Restore by move: the slot names itself, opting into the checkout; `finishSlot`
            // releases it on every path that ends the slot.
            const lookup = hc.lookupAndRestorePlanned(
                &slot.cache,
                &slot.moe_seq_offset,
                slot.ssm_entries,
                xfm_ptr.s,
                slot.full_prompt,
                slot.has_tools,
                slot.media,
                if (dfl_target) |*dc| .{ .cache = &dc.cache, .base_pos = &dfl_base } else null,
                if (mtp_kv) |k| .{ .cache = k, .base_pos = &mtp_base, .head = mtp_head, .tail_hidden = &mtp_tail } else null,
                entries_mod.slotKey(slot),
                slot.skip_prefix_cache or slot.cache_variant != 0,
                // The restore the slot's one check priced (PC22); none without a reserve, deciding here as before.
                if (reserve_live.of(sch) != null) slot.restore_plan else null,
            ) catch |err| blk: {
                log.warn("[hot-cache] lookup failed: {s} — proceeding with cold prefill\n", .{@errorName(err)});
                break :blk prefix_cache_mod.LookupResult{ .matched = 0, .full_match = false };
            };
            if (lookup.matched > 0 and lookup.matched <= slot.full_prompt.len) {
                hot_matched = @intCast(lookup.matched);
                prefill_tokens = slot.full_prompt[hot_matched..];
                hot_checked_out = lookup.checked_out or lookup.slot_owned;
                slot.restored_entry = lookup.entry_id;
                slot.restored_disk_id = lookup.disk_id;
                if (lookup.checked_out) {
                    // The checked check-out move took the entry's KV into the slot's account with the claim the
                    // check left off the slot's persistent class (`Ledger.checkOut`).
                    slot.restore_plan.checkout = false;
                } else if (!lookup.slot_owned and lookup.entry_id != 0) {
                    // A share: the slot's loan keeps the entry from giving credit until the slot holds none of it.
                    entries_mod.loanToSlot(sch, slot, lookup.entry_account);
                }
                // The ownership rule: a RAM restore shares its checkpoint's state until the first forward writes it.
                if (lookup.state_shared) slot.state_shared_step = hot_matched;
            }
            if (dfl_target) |*dc| {
                // Adopt only a context that lines up EXACTLY with the trunk
                // cursor — `nextDflash` asserts `absLen() == cache.step`, and
                // a blind start is always a valid fallback.
                if (lookup.dflash_base != null and dfl_base + dc.cache.step == hot_matched) {
                    dc.base_pos = dfl_base;
                    dflash_restored = dc.*;
                } else {
                    dc.deinit();
                }
                dfl_target = null;
            }
            if (mtp_target) |*mc| {
                // A decode-end restore lands one row past the history: append that row first.
                if (lookup.mtp_base != null and mtp_tail.ctx != null and mtp_base + mc.step() + 1 == hot_matched and hot_matched < slot.full_prompt.len) {
                    slot.mtp.?.appendHistory(xfm_ptr, mc, slot.full_prompt[hot_matched .. hot_matched + 1], mtp_tail, @intCast(mc.step()), null, slot.allocator) catch |err| {
                        log.warn("[hot-cache] mtp history row append failed: {s} — head starts blind\n", .{@errorName(err)});
                    };
                }
                // Same exact-alignment rule (the Generator asserts
                // `base + step == ssm_cp_offset` on adoption).
                if (lookup.mtp_base != null and mtp_base + mc.step() == hot_matched) {
                    mtp_restored = .{ .cache = mc.*, .base = mtp_base };
                } else {
                    mc.deinit();
                }
                mtp_target = null;
            }
        }
    };

    // A request admitted at another prefill's chunk boundary must not turn into a long prefill of its
    // own: the restore covered less than the pre-filter peeked (SSD tier, lien, QSA gap, a checkout
    // taken meanwhile). Nothing has been forwarded yet, so hand the entry back and let it wait.
    if (slot.boundary_max_tail) |max_tail| if (prefill_tokens.len > max_tail) {
        resetRestoredSlot(slot);
        // Back in `pending`: its record goes, and its next admission is checked afresh.
        reserve_live.unstart(sch, slot);
        return error.BoundaryTailTooLarge;
    };

    // Phase 1 (perf-plan): forward the SSM-checkpoint stride from the
    // LoadedModel so the prefill loop snapshots SSM state at stride-aligned
    // positions for hybrid archs. Plain-attn models have empty ssm_entries
    // and ignore the stride entirely (no-op even at stride > 0). When the
    // hot prefix cache is disabled or off, set stride to 0 to skip
    // snapshot work that would just be discarded.
    const cp_stride: u32 = if (slot.prefix_cache != null) slot.model.ssm_checkpoint_stride else 0;
    const cp_max: u32 = slot.model.ssm_checkpoint_max;

    // The restore returned: its transient ends, and what it restored reads as held by the ownership rule (a checkout's
    // KV is the slot's; a RAM share stays the hot cache's until the first forward copies it).
    slot.checked_out_restore = hot_checked_out;
    reserve_live.restored(sch, slot);
    // Restored: the prompt holds no entry for its restore any more (D8). A checkout planned but not taken (the
    // lookup fell back to a share) prices the copy its first write makes.
    entries_mod.holdFor(sch, slot, .none);
    if (slot.restore_plan.checkout and !entries_mod.claimCheckout(sch, slot, slot.restore_plan.checkout_bytes)) {
        // Refused, nothing claimed: nothing has been forwarded, so hand the restore back and wait in `pending`; the
        // next check prices the restore as the cache is then.
        log.info("[admission] held: the planned checkout fell back to a share, and the {d} MB its first write copies do not fit; the prompt waits\n", .{slot.restore_plan.checkout_bytes >> 20});
        slot.restore_plan = .{};
        resetRestoredSlot(slot);
        reserve_live.unstart(sch, slot);
        return error.HeldForMemory;
    }
    slot.restore_plan = .{};

    // The prefill width for this request, chosen after the restore. Falls back to the load-time pin without the hook
    // or the arch opt-in.
    const req_prefill_chunk: u32 = if (slot.model.config) |cfg| blk: {
        const pick = scheduler_mod.prefill_request_chunk orelse break :blk cfg.pinned_prefill_chunk;
        const reasked = pick(
            cfg,
            slot.full_prompt.len,
            slot.max_tokens,
            slot.cache.config,
            hot_matched,
            slot.cache.residentCapacityTokens(),
            hot_checked_out,
            admit_spec,
        );
        break :blk pricedWidth(reasked, slot.admitted_chunk);
    } else 0;

    // Chunk-boundary decode yields: the hook advances already-decoding
    // streams between this prefill's chunks. Ticks hosted here are billed
    // out of prefill_ns below (the decoding slots got the time).
    var interleave_ctx = InterleaveCtx{ .sch = sch, .slot = slot, .chunk_sw = io_util.Stopwatch.init(sch.io) };
    var write_through_ctx = WriteThroughCtx{ .slot = slot };
    // Per-chunk prefill width context. Stack-scoped like `interleave_ctx`.
    var width_ctx = ChunkWidthCtx{
        .sch = sch,
        .slot = slot,
        .cfg = slot.model.config,
        .kv_bits = if (slot.cache.config.scheme == .off) 16 else slot.cache.config.bits,
    };

    // Ownership of the restored spec caches transfers AT THE CALL:
    // initWithOptions adopts them and frees them via its own errdefers on
    // any failure past adoption (a mid-prefill disconnect throws
    // error.Cancelled from its chunk loop). MtpCacheRef/DflashCtx hold the
    // KVCache BY VALUE, so a second deinit from our errdefers walked freed
    // mlx handles — SIGSEGV in freeKVEntry (issue #266). Clear FIRST.
    const dflash_pass = dflash_restored;
    dflash_restored = null;
    const mtp_pass = mtp_restored;
    mtp_restored = null;
    // Restore by move, the transfer: the last point at which nothing has written to `slot.cache`.
    // Everything above can still refuse and `releaseCheckout` then hands the entry back whole;
    // nothing between here and `initWithOptions` may fail.
    if (slot.prefix_cache) |hc| hc.donateCheckout(entries_mod.slotKey(slot));
    const graphs_were = mlx.setCudaGraphs(mlx.prefillKeepsCudaGraphs());
    defer _ = mlx.setCudaGraphs(graphs_were);
    var gen = Generator.initWithOptions(
        sch.io,
        slot.allocator,
        xfm_ptr,
        slot.model.tokenizer.?,
        prefill_tokens,
        slot.max_tokens,
        sampling,
        slot.eos_token_ids,
        .{
            .pld_enabled = use_pld,
            .drafter_enabled = use_drafter,
            .drafter = if (use_drafter) slot.drafter else null,
            .drafter_block_size = slot.drafter_block_size,
            .dflash_enabled = use_dflash,
            .dflash = if (use_dflash) slot.dflash else null,
            .dflash_policy = use_dflash and generate_mod.Generator.dflashPolicyFor(slot.model.config.?),
            // The dflash-resolved block rides the shared drafter_block_size.
            .dflash_block_size = slot.drafter_block_size,
            // Use the resolved thinking mode and normalize the M5/block-16
            // calibration to this machine's effective assistant width.
            .dflash_min_accepted_per_round = dflashGateMinimum(
                slot.drafter_block_size,
                slot.enable_thinking,
                slot.model.config.?.isMoe(),
            ),
            .mtp_enabled = use_mtp or dsv4_spec_intent,
            .mtp_acceptance = slot.model.config.?.mtpAcceptance(generate_mod.mtp_acceptance_default),
            .mtp_greedy_tail = generate_mod.mtpGreedyTailFor(slot.model.config.?.mtp_greedy_tail_override),
            .mtp = if (use_mtp) slot.mtp else null,
            // The model's head before this request's opt-out (`entry.mtp` already ANDs `--no-mtp`).
            .model_has_mtp = slot.mtp != null,
            .mtp_depth = slot.mtp_depth,
            .lookup_prompt = slot.full_prompt,
            .ctx = slot.ctx,
            // Regular path: skip the lazy preforward so cache.step lands at
            // exactly prompt_len with t1 NOT in cache. Generator.next's
            // transition shim sync-forwards [t1] on the first decode call.
            // PLD/drafter/MTP init paths already skip preforward unconditionally.
            .skip_lazy_preforward = !use_pld and !use_drafter and !use_mtp and !use_dflash,
            .speech = slot.speech,
            .ssm_checkpoint_stride = cp_stride,
            .ssm_checkpoint_max = cp_max,
            .ssm_low_anchors = if (xfm_ptr.config.longCtxGated()) kv_disk_cache.SSM_DISK_LOW_ANCHORS else 0,
            .ssm_checkpoint_pos_offset = hot_matched,
            // A restored prefix already holds its image rows: the splice
            // resumes at the placeholder count inside the matched prefix.
            .vision_rows_before = if (slot.vision_embeddings != null and hot_matched > 0)
                generate_mod.countSpliceRows(@ptrCast(slot.full_prompt[0..hot_matched]), xfm_ptr.config.image_token_id, xfm_ptr.config.audio_token_id, xfm_ptr.config.video_token_id)
            else
                0,
            // The width the admission guard billed for this request; the forward can never run wider.
            .pinned_prefill_chunk = companyPrefillChunk(req_prefill_chunk, scheduler_mod.decodingCount(sch)),
            .decode_share_width_cap = promptLogprobsWidthCap(slot.prompt_logprobs, decodeShareAdmissionCap(scheduler_mod.liveDecodingCount(sch), prefillDecodeShare())),
            .dflash_ctx_restored = dflash_pass,
            .mtp_cache_restored = mtp_pass,
            // Abandoned-prefill abort: the conn thread sets slot.cancelled
            // when the client disconnects; the chunk loop checks it between
            // chunks so a ghost 40K prefill stops within one chunk.
            .cancel_flag = &slot.cancelled,
            // Salvage sink: on abort the Generator moves its captured SSM
            // stride checkpoints here (they die with the failed
            // construction otherwise) so the cancelled-prefill commit can
            // restore hybrids too.
            .cancelled_checkpoint_sink = &slot.cancelled_prefill,
            .checkpoints_seen = &slot.prefill_checkpoints,
            .prefill_progress = if (publish_progress) &sch.inflight_prefill_tokens else null,
            .prefill_expected = if (publish_progress) &sch.inflight_prefill_expected else null,
            .interleave_hook = .{ .ctx = &interleave_ctx, .call = interleaveDecodeTickCb, .idle = interleaveIdleCb },
            .chunk_sync_hook = .{ .ctx = &interleave_ctx, .call = @import("prefill_interleave.zig").chunkSyncCb },
            .write_through_hook = if (writeThroughArmed(slot, prefill_tokens.len))
                .{ .ctx = &write_through_ctx, .call = prefillWriteThroughCb }
            else
                null,
            .chunk_width_hook = if (scheduler_mod.prefill_chunk_adapt != null and !slot.prompt_logprobs)
                .{ .ctx = &width_ctx, .call = chunkWidthCb, .confirm = chunkWidenConfirmCb }
            else
                null,
            // The install above is process-wide, so it is not the arch gate.
            .adaptive_chunk_width = adaptiveChunkWidthFor(width_ctx.cfg),
            // Init reads logprobs in the split-prefill final-token forward,
            // before any post-init field write.
            .logprobs_n = slot.logprobs_n,
            .prompt_logprobs = if (slot.prompt_logprobs) slot.freshPromptLogprobs() else null,
        },
    ) catch |err| {
        cancelled_prefill = err == error.Cancelled;
        // What the slot restored, so the cancelled commit can tell new chunks from the entry it started on.
        if (cancelled_prefill) slot.cached_tokens = hot_matched;
        return err;
    };
    slot.prefill_interleaved_ns = interleave_ctx.decode_ns;
    gen.timeout_ns = slot.timeout_ns;
    gen.logprobs_n = slot.logprobs_n;
    gen.warm = slot.warm;
    if (slot.times_rounds) gen.timeRounds();

    slot.legacy_gen = gen;
    // The last chunks' transient is freed AFTER the loop's own per-chunk clear, so it
    // parks in MLX's pool up to the cap and the first decode tick allocates on top of
    // it. Returned once here, at the handover — long-context gate only.
    if (slot.legacy_gen) |*g| g.clearPoolBeforeDecode();
    // The conn thread's `cached_tokens` counted against `xfm.cache` (legacy
    // global cache) which the slot doesn't use. The slot's `cached_tokens`
    // is the hot-cache match (or 0 if the hot cache missed / isn't
    // configured) — those are the only tokens actually present in slot.cache
    // before this turn's prefill. With this override, slot.prompt_tokens
    // reports the full prompt length: gen.prompt_tokens (= prefill_tokens.len)
    // covers the un-cached tail, and `hot_matched` covers the restored prefix.
    slot.cached_tokens = hot_matched;
    slot.prompt_tokens = gen.prompt_tokens + slot.cached_tokens;
    slot.state = .decoding;
    if (hot_matched == 0) {
        const cold_pos = if (slot.moe_seq_offset > 0) slot.moe_seq_offset else slot.cache.step;
        _ = restore_dump.dumpRestoreIfEnabled(&slot.cache, slot.ssm_entries, xfm_ptr.s, .{
            .kind = "cold",
            .pos = cold_pos,
            .source = "cold",
        });
    }
}

/// Sum the in-flight generated tokens over the active slots for the live-tok/s
/// gauge, EXCLUDING any slot that already finished/cancelled/errored this tick
/// (its tokens were counted into `generation_tokens_total` by `finishSlot`, so
/// including them here would double-count — and would leave a stale non-zero
/// aggregate once the last slot finishes, breaking the "at rest ⇒ live == total"
/// invariant). Generic over the slot type so the exact filter is unit-testable
/// with a lightweight stub; the real caller passes `[]*Slot`.
pub fn sumInflightGeneratedTokens(active: anytype) u64 {
    var inflight: u64 = 0;
    for (active) |s| {
        if (s.finished or s.error_code != null or s.cancelled.load(.acquire)) continue;
        inflight += @as(u64, s.completion_tokens);
    }
    return inflight;
}

// ── tests ──

test "module import admission bounds envelope loads and rejects overflowing bills" {
    const Tensor = kv_disk_cache.module_record.Tensor;
    const tensors = [_]Tensor{ .{ .name = "a", .dtype = "F32", .shape = &.{4}, .bytes = 16 }, .{ .name = "b", .dtype = "F32", .shape = &.{8}, .bytes = 32 } };
    const peak = try moduleImportPeak(100, &tensors);
    try testing.expect(peak >= 100 + 3 * (16 + 32) + 2 * @sizeOf(plugin_abi.AuxTensor));
    try testing.expectEqual(@as(u64, 1 << 40), try moduleImportPeak(1 << 40, &tensors));
    const too_large = [_]Tensor{.{ .name = "a", .dtype = "F32", .shape = &.{1}, .bytes = std.math.maxInt(u64) }};
    try testing.expectError(error.Overflow, moduleImportPeak(1, &too_large));
    try testing.expectEqual(std.math.maxInt(u64), try moduleImportPeak(std.math.maxInt(u64), &tensors));
}

test "sumInflightGeneratedTokens sums active slots, excludes finished/cancelled/errored" {
    // Lightweight stub carrying exactly the fields the aggregate reads — proves
    // the live-gauge filter without constructing a real (mlx-backed) Slot.
    const StubSlot = struct {
        completion_tokens: u32,
        finished: bool,
        error_code: ?[]const u8,
        cancelled: std.atomic.Value(bool),
        fn make(tok: u32) @This() {
            return .{ .completion_tokens = tok, .finished = false, .error_code = null, .cancelled = std.atomic.Value(bool).init(false) };
        }
    };
    var a = StubSlot.make(10);
    var b = StubSlot.make(20);
    var done = StubSlot.make(99);
    done.finished = true; // already counted in generation_tokens_total
    var errd = StubSlot.make(50);
    errd.error_code = "OutOfMemory";
    var cxl = StubSlot.make(7);
    cxl.cancelled.store(true, .release);

    // Two still-decoding slots (10 + 20); the finished/errored/cancelled ones
    // are excluded, so the aggregate is 30 — never double-counting the tail.
    const active = [_]*StubSlot{ &a, &b, &done, &errd, &cxl };
    try testing.expectEqual(@as(u64, 30), sumInflightGeneratedTokens(active[0..]));

    // At rest: the last decoding slot finishes ⇒ aggregate collapses to 0,
    // pinning the "live == total at rest" invariant test_metrics.sh checks.
    a.finished = true;
    b.finished = true;
    try testing.expectEqual(@as(u64, 0), sumInflightGeneratedTokens(active[0..]));
}

test "pricedWidth: a re-ask after an eviction never widens past the record's priced width; a narrower one runs" {
    try testing.expectEqual(@as(u32, 1024), pricedWidth(4096, 1024));
    try testing.expectEqual(@as(u32, 512), pricedWidth(512, 1024));
    // An unchecked slot (no reserve, a test scheduler) keeps the re-ask.
    try testing.expectEqual(@as(u32, 4096), pricedWidth(4096, 0));
}
