//! Prefill of one slot.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const transformer_mod = @import("transformer.zig");
const generate_mod = @import("generate.zig");
const repro = @import("repro.zig");
const model_mod = @import("../../sdk/config/model.zig");
const prefix_cache_mod = @import("cache/prefix_cache.zig");
const restore_dump = @import("cache/restore_dump.zig");
const kv_disk_cache = @import("cache/ssd/disk_tier.zig");
const media_span = @import("../../sdk/kv/media_span.zig");
const log = @import("../../sdk/util/log.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const plugin_driver = @import("plugin/driver.zig");
const tensor_prefix = @import("cluster/tensor_prefix.zig");
const plugin_abi = @import("../../abi/plugin.zig");
const plugin_settle = @import("plugin/settle.zig");
const HostPrefix = @import("plugin/host_prefix.zig");
const Transformer = transformer_mod.Transformer;
const KVCache = transformer_mod.KVCache;
const Generator = generate_mod.Generator;
const dflash_mod = @import("spec/dflash/dflash.zig");
const testing = std.testing;

const cache_budget = @import("cache/budget.zig");
const publishHotCacheResidency = cache_budget.publishHotCacheResidency;
const commitModuleBoundary = @import("commit.zig").commitModuleBoundary;
const noteAwaited = @import("commit.zig").noteAwaited;
const prefillDecodeShare = @import("prefill_interleave.zig").prefillDecodeShare;
const InterleaveCtx = @import("prefill_interleave.zig").InterleaveCtx;
const companyPrefillChunk = @import("prefill_interleave.zig").companyPrefillChunk;
const liveStreams = @import("prefill_interleave.zig").liveStreams;
const promptLogprobsWidthCap = @import("prefill_interleave.zig").promptLogprobsWidthCap;
const decodeShareAdmissionCap = @import("prefill_interleave.zig").decodeShareAdmissionCap;
const resetRestoredSlot = @import("prefill_interleave.zig").resetRestoredSlot;
const prefillWriteThroughCb = @import("prefill_interleave.zig").prefillWriteThroughCb;
const WriteThroughCtx = @import("prefill_interleave.zig").WriteThroughCtx;
const writeThroughArmed = @import("prefill_interleave.zig").writeThroughArmed;
const ChunkWidthCtx = @import("prefill_interleave.zig").ChunkWidthCtx;
const chunkWidenConfirmCb = @import("prefill_interleave.zig").chunkWidenConfirmCb;
const chunkWidthCb = @import("prefill_interleave.zig").chunkWidthCb;
const interleaveDecodeTickCb = @import("prefill_interleave.zig").interleaveDecodeTickCb;
const Scheduler = @import("scheduler.zig").Scheduler;
const postEvictionPrefillChunk = @import("scheduler/params.zig").postEvictionPrefillChunk;
const adaptiveChunkWidthFor = @import("scheduler/params.zig").adaptiveChunkWidthFor;
const Slot = @import("slot.zig").Slot;
const dflashGateMinimum = @import("spec/dflash_gate.zig").dflashGateMinimum;
const specInitWiring = @import("spec/wiring.zig").specInitWiring;
const publishLiveKvResidency = @import("step.zig").publishLiveKvResidency;
const finish_mod = @import("finish.zig");
const scheduler_mod = @import("scheduler.zig");
const billedKvBits = @import("admission/bills.zig").billedKvBits;
const intree = @import("plugin/intree.zig");

/// Hands the plugin `prompt`, the slot's prompt or a start of it, of which its state holds the first `n` tokens.
fn beginModulePrompt(slot: *Slot, binding: prefix_cache_mod.ModuleBinding, prompt: []const u32, n: usize) !void {
    const id = plugin_settle.slotId(slot.model.transformer.?.plugin.?, &slot.ctx);
    const capture = if (slot.prefix_cache) |hc|
        hc.ram_enabled and hc.max_entries > 0 and (binding.peer == null or slot.tensorPrefixEligible())
    else
        false;
    const v = plugin_driver.auxBeginPrompt(binding.xfm, id, prompt, slot.vision_embeddings, n, capture);
    if (!v.isOk()) {
        log.err("[hot-cache] module prompt setup failed: {s}\n", .{v.why.slice()});
        return if (v.code == .unsupported) error.PluginForwardUnsupported else error.PluginForwardFailed;
    }
    if (binding.peer) |p| {
        if (mlx.errorPending() or !try tensor_prefix.begin(p, id, prompt, n, capture))
            return error.PluginForwardFailed;
    }
    slot.cache.step = n;
    slot.moe_seq_offset = n;
}

/// Even a cache bypass must reset every rank's live prompt, including a retry on the same slot.
pub fn restoreModulePrompt(sch: *Scheduler, slot: *Slot, binding: prefix_cache_mod.ModuleBinding) !usize {
    const id = plugin_settle.slotId(slot.model.transformer.?.plugin.?, &slot.ctx);
    try plugin_driver.bindHostPrefix(binding.xfm, &slot.ctx);
    // Only a RAM restore names its entry; a disk restore or a miss must not inherit the previous request's.
    if (slot.prefix_cache) |hc| hc.last_restored_used = null;
    var selected = modulePromptMatch(slot, binding, true);
    var n = if (selected) |match| restoreModuleMatch(sch, slot, binding, match, id) else 0;
    // The plugin holds no such cut: what an entry restores whole.
    if (n == 0) if (selected) |match| if (match.cut > 0) {
        selected = modulePromptMatch(slot, binding, false);
        n = if (selected) |whole| restoreModuleMatch(sch, slot, binding, whole, id) else 0;
    };
    slot.cached_tokens = 0;
    slot.restored_entry = 0;
    const had_error = mlx.errorPending();
    beginModulePrompt(slot, binding, slot.full_prompt, n) catch |err| {
        if (n == 0) return err;
        if (binding.peer) |p| if (p.failed) return err;
        const passing = kv_disk_cache.restoreFailurePassing(err, had_error);
        mlx.dropLatchedErrorUnless(had_error);
        if (selected) |match| if (match.source == .disk and !passing) slot.prefix_cache.?.disk.?.retireModule(match.disk_id);
        n = 0;
        try beginModulePrompt(slot, binding, slot.full_prompt, 0);
    };
    if (n > 0) if (selected) |match| {
        if (match.source == .ram) slot.restored_entry = match.entry_id;
        log.info("[hot-cache] module restored source={s} id={d} position={d}{s}\n", .{ @tagName(match.source), if (match.source == .ram) match.entry_id else match.disk_id, n, if (match.cut > 0) " (cut from a longer entry)" else "" });
    };
    return n;
}

/// Shared starts are cut on this grid, so a prompt that parts a few tokens earlier still finds one.
const SHARED_GRID: usize = 256;
/// The fewest rows a cut must save the next prompt: it costs this one a second forward.
const SHARED_MIN: usize = 4096;

/// Whether prompts that share a start need its state saved there. A pair's plugin cannot cut a saved state itself, and
/// the host cuts its own KV rows but no recurrent state.
fn startsServe(slot: *const Slot, binding: prefix_cache_mod.ModuleBinding) bool {
    if (binding.xfm.plugin.?.host_prefix == null) return binding.xfm.prefillsWholePrompt();
    return if (slot.ctx.ssm_entries) |states| states.len > 0 else false;
}

/// Where to cut `slot`'s prompt, of which `restored` tokens are held, to save the start it shares with a saved prompt or
/// with one that waits; null where the next prompt gains too little.
pub fn sharedCut(sch: *Scheduler, slot: *Slot, binding: prefix_cache_mod.ModuleBinding, restored: usize) ?usize {
    if (binding.peer == null or !startsServe(slot, binding) or !slot.tensorPrefixEligible()) return null;
    const hc = slot.prefix_cache orelse return null;
    if (!hc.ram_enabled or hc.max_entries == 0 or hc.whole_prompts) return null;
    var shared = hc.sharedModuleStart(binding, slot.full_prompt, slot.media, slot.has_tools, slot.cache.config);
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        for ([_][]const *Slot{ sch.pending.items, sch.prefilling[sch.prefilling_from..sch.n_prefilling] }) |queued| for (queued) |s| {
            if (s == slot or s.model != slot.model or s.cache_variant != slot.cache_variant or s.has_tools != slot.has_tools) continue;
            if (!s.tensorPrefixEligible() or !std.meta.eql(s.cache.config, slot.cache.config)) continue;
            shared = @max(shared, prefix_cache_mod.sharedStart(s.full_prompt, slot.full_prompt, media_span.mediaSharedBound(s.media, slot.media)));
        };
    }
    // The host saves this prompt that far itself.
    if (binding.xfm.plugin.?.host_prefix != null and shared >= HostPrefix.target(slot.full_prompt.len)) return null;
    // The start is read as text. Where the cache declines it, the state stands one token past it, and the prompt's own
    // boundary needs another before its last.
    const cut = @min(shared, media_span.textLen(slot.media), slot.full_prompt.len -| 3) / SHARED_GRID * SHARED_GRID;
    return if (cut >= restored + SHARED_MIN and fitsBesideStart(slot, cut)) cut else null;
}

/// Whether `slot`'s prompt fits with a second state of its first `n` tokens: the saved one, or the copy its cache makes
/// when it grows past them.
fn fitsBesideStart(slot: *const Slot, n: usize) bool {
    const fits = scheduler_mod.prefill_admission_fits orelse return true;
    const cfg = slot.model.config orelse return true;
    return fits(cfg, slot.full_prompt.len + n, slot.max_tokens, slot.cache.config, 0, 0, false, slot.enable_mtp);
}

/// One forward over `ids`, for a plugin that chunks its own prompts.
fn readWhole(slot: *Slot, ids: []const u32) !void {
    const input = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
    defer _ = mlx.mlx_array_free(input);
    slot.ctx.prefill = true;
    slot.ctx.no_logits = true;
    defer {
        slot.ctx.prefill = false;
        slot.ctx.no_logits = false;
    }
    _ = mlx.mlx_array_free(try slot.model.transformer.?.forwardWith(&slot.ctx, input));
    try mlx.checkError();
}

/// Reads `slot`'s prompt from `from` to `cut` as a prompt of its own, which saves the state at `cut` on every rank, and
/// goes on from there with the whole prompt. Returns the tokens the plugin's state then holds, 0 where it starts over.
pub fn readSharedStart(sch: *Scheduler, slot: *Slot, binding: prefix_cache_mod.ModuleBinding, from: usize, cut: usize, chunks: Generator.InitOptions) !usize {
    const xfm = slot.model.transformer.?;
    const ids = slot.full_prompt[0 .. cut + 1];
    try beginModulePrompt(slot, binding, ids, from);
    if (xfm.plugin.?.host_prefix != null) {
        // In the chunks of any prompt, with the other requests' turns between them.
        var read = try Generator.initWithOptions(sch.io, slot.allocator, xfm, slot.model.tokenizer.?, ids[from..], 1, .{ .temperature = 0 }, &.{}, chunks);
        // The slot goes on with this state, and Recall records its whole prompt.
        read.ctx.plugin_slot = 0;
        if (read.prompt_ids_alloc) |a| a.free(read.prompt_ids_owned);
        read.prompt_ids_alloc = null;
        read.prompt_ids_owned = &.{};
        read.deinit(slot.allocator);
    } else try readWhole(slot, ids[from..]);
    const hc = slot.prefix_cache.?;
    // A prompt's last token runs too.
    var at = ids.len;
    noteAwaited(sch, slot);
    slot.module_start = commitModuleBoundary(slot, ids, slot.ctx.plugin_slot, binding, hc);
    if (slot.module_start) |saved| if (saved.entry_id != 0) {
        hc.holdSharedStart(saved.entry_id);
        publishHotCacheResidency(sch);
        // On from the saved state, as every later prompt: one token past the grid the same rows round otherwise.
        plugin_settle.release(xfm, &slot.ctx);
        const id = plugin_settle.slotId(xfm.plugin.?, &slot.ctx);
        try plugin_driver.bindHostPrefix(xfm, &slot.ctx);
        at = hc.restoreModule(binding, saved.entry_id, id);
        log.info("[hot-cache] saved the first {d} of {d} prompt tokens for the prompts that share them\n", .{ at, slot.full_prompt.len });
    };
    const had_error = mlx.errorPending();
    beginModulePrompt(slot, binding, slot.full_prompt, at) catch |err| {
        if (at == 0) return err;
        if (binding.peer) |p| if (p.failed) return err;
        mlx.dropLatchedErrorUnless(had_error);
        if (err == error.PluginForwardUnsupported) {
            // A plugin that reads a prompt in one piece or not at all: nothing restores the start, and no later prompt is cut.
            if (slot.module_start) |saved| hc.dropModuleBoundary(saved, "the plugin goes on from no cut");
            slot.module_start = null;
            hc.whole_prompts = true;
        }
        // The other ranks start no prompt over in a state that has run.
        plugin_settle.release(xfm, &slot.ctx);
        _ = plugin_settle.slotId(xfm.plugin.?, &slot.ctx);
        try plugin_driver.bindHostPrefix(xfm, &slot.ctx);
        try beginModulePrompt(slot, binding, slot.full_prompt, 0);
        return 0;
    };
    return at;
}

fn modulePromptMatch(slot: *Slot, binding: prefix_cache_mod.ModuleBinding, cuts: bool) ?prefix_cache_mod.ModuleMatch {
    if (slot.skip_prefix_cache or (binding.peer != null and !slot.tensorPrefixEligible())) return null;
    const hc = slot.prefix_cache orelse return null;
    if (!hc.ram_enabled or hc.max_entries == 0) return null;
    if (!cuts) return hc.findWholeModuleMatch(binding, slot.full_prompt, slot.has_tools, slot.media, slot.vision_embeddings, slot.cache.config);
    return hc.findModuleMatch(binding, slot.full_prompt, slot.has_tools, slot.media, slot.vision_embeddings, slot.cache.config);
}

fn restoreModuleMatch(sch: *Scheduler, slot: *Slot, binding: prefix_cache_mod.ModuleBinding, match: prefix_cache_mod.ModuleMatch, id: u32) usize {
    if (match.source == .ram and match.cut > 0) return slot.prefix_cache.?.restoreModuleCut(binding, match.entry_id, id, match.cut);
    if (match.source == .ram) return slot.prefix_cache.?.restoreModule(binding, match.entry_id, id);
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    const restored = restoreDiskModule(sch, slot, binding, match, id) catch |err| {
        // Asked while the latch still stands: a passing failure keeps the record.
        if (!kv_disk_cache.restoreFailurePassing(err, had_error)) slot.prefix_cache.?.disk.?.retireModule(match.disk_id);
        log.warn("[disk-cache] module import id={d} failed: {s}; prefilling cold\n", .{ match.disk_id, @errorName(err) });
        return 0;
    };
    return if (restored) match.n else 0;
}

pub const ModuleImportProbe = struct {
    sch: *Scheduler,
    cfg: *const model_mod.ModelConfig,
    peak: u64,
    body_bytes: u64 = 0,

    pub fn fits(ctx: ?*anyopaque) bool {
        const self: *@This() = @ptrCast(@alignCast(ctx.?));
        const staged = @import("cache/budget.zig").stagedHostBytes(self.sch) -| self.body_bytes;
        return self.peak <= @import("admission/prefill_chunk.zig").prefillHeadroomNow(self.cfg, staged);
    }
};

/// Plan and admit before loading any part. Keep all inputs private until exact restore and prompt setup succeed.
fn restoreDiskModule(sch: *Scheduler, slot: *Slot, binding: prefix_cache_mod.ModuleBinding, match: prefix_cache_mod.ModuleMatch, id: u32) !bool {
    const hc = slot.prefix_cache orelse return false;
    const d = if (hc.disk) |*disk| disk else return false;
    const header = try d.readModuleHeader(match.disk_id);
    defer d.allocator.free(header);
    var peak: u64 = 0;
    if (!plugin_driver.auxImportPlan(binding.xfm, header, &peak).isOk()) return error.ModuleImportPlanFailed;
    const inventory = d.moduleInventory(match.disk_id) orelse return false;
    peak = try moduleImportPeak(peak, inventory);
    var probe: ModuleImportProbe = .{ .sch = sch, .cfg = slot.model.config orelse return false, .peak = peak };
    noteAwaited(sch, slot);
    const admitted = hc.evictLruToAdmit(slot.full_prompt.len, &probe, ModuleImportProbe.fits, false).admitted;
    publishHotCacheResidency(sch);
    if (!admitted) {
        log.info("[disk-cache] module import id={d} skipped: peak {d} bytes does not fit\n", .{ match.disk_id, peak });
        return false;
    }
    try importModuleSnapshot(slot, binding, match, id, d, header);
    return true;
}

/// A matching inventory uses the planner's full peak; a mismatching one must be rejected
/// before destination allocation. Bound its loader overlap, maps and header/name copies too.
pub fn moduleImportPeak(planned: u64, inventory: []const kv_disk_cache.module_record.Tensor) !u64 {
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
    const p = (hc.respellPrompt(slot.allocator, slot.full_prompt, slot.media, slot.mrope_pos, slot.has_tools, slot.cache.config, tok) catch null) orelse return false;
    // Admission billed the prompt as sent plus `max_tokens` and checked the context: the respelling stays inside both.
    const billed = slot.full_prompt.len + slot.max_tokens;
    const context: usize = @import("admission/context.zig").getEffectiveContextLength(&xfm.config);
    if (p.ids.len >= @min(billed, context)) {
        slot.allocator.free(p.ids);
        slot.allocator.free(p.media);
        if (p.mrope) |m| slot.allocator.free(m);
        return false;
    }
    log.info("  [hot-cache] respelled the prompt as the cache spells its answers ({d} -> {d} tokens)\n", .{ slot.full_prompt.len, p.ids.len });
    slot.allocator.free(slot.full_prompt);
    slot.allocator.free(slot.media);
    slot.full_prompt = p.ids;
    slot.media = p.media;
    if (p.mrope) |m| {
        slot.allocator.free(slot.mrope_pos.?);
        slot.mrope_pos = m;
        slot.mrope_total = p.ids.len;
        slot.ctx.mrope_pos = m;
        slot.ctx.mrope_total = p.ids.len;
    }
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
    slot.ctx.kv_attn_verify_fused = slot.kv_attn_verify_fused;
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
    const use_mtp = wiring.use_mtp;
    const pr_group = @import("batched/prefill_rows.zig").forSlot(slot);
    const use_drafter = wiring.use_drafter;
    const use_dflash = wiring.use_dflash;
    // Resident MTP head for lazy fallback inside DFlashPol when both are loaded.
    // Gated on M5 NAX (measured silicon) so non-NAX default behaviour stays unchanged;
    // no MTP prefill runs up front (mtp_cache initializes lazily only if DFlash falls back).
    const dflash_policy_on = use_dflash and generate_mod.Generator.dflashPolicyFor(slot.model.config.?, slot.dflash.?.config.isDflash2());
    const dflash_mtp_standby = dflash_policy_on and transformer_mod.verifyQmmNaxAvailable() and slot.dflash != null and slot.mtp != null and slot.dflash.?.lilicorr == null and slot.dflash.?.markov == null;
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
    // Past 0, the restored module state took its entry over and holds this many tokens before it regrows.
    var moved_capacity: u64 = 0;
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
        const resume_at = plugin_driver.resumePrompt(xfm_ptr, &slot.ctx, slot.cache_variant, slot.full_prompt, slot.vision_embeddings);
        const resumed: u64 = resume_at orelse 0;
        if (resumed > 0) {
            hot_matched = @intCast(resumed);
            prefill_tokens = slot.full_prompt[resumed..];
            slot.cache.step = resumed;
            log.info("[dsv41] resumed {d} of {d} prompt tokens\n", .{ resumed, slot.full_prompt.len });
        }
    }
    if (module_binding == null) if (slot.prefix_cache) |hc| {
        if (hot_matched == 0 and !slot.sampling.repeats() and !slot.skip_prefix_cache and respellPrompt(slot, hc, xfm_ptr))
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
            const lookup = hc.lookupAndRestoreWithMedia(
                &slot.cache,
                &slot.moe_seq_offset,
                slot.ssm_entries,
                xfm_ptr.s,
                slot.full_prompt,
                slot.has_tools,
                slot.media,
                if (dfl_target) |*dc| .{ .cache = &dc.cache, .base_pos = &dfl_base } else null,
                if (mtp_kv) |k| .{ .cache = k, .base_pos = &mtp_base, .head = mtp_head, .tail_hidden = &mtp_tail } else null,
                @intFromPtr(slot),
                slot.skip_prefix_cache,
            ) catch |err| blk: {
                log.warn("[hot-cache] lookup failed: {s} — proceeding with cold prefill\n", .{@errorName(err)});
                break :blk prefix_cache_mod.LookupResult{ .matched = 0, .full_match = false };
            };
            if (lookup.matched > 0 and lookup.matched <= slot.full_prompt.len) {
                hot_matched = @intCast(lookup.matched);
                prefill_tokens = slot.full_prompt[hot_matched..];
                hot_checked_out = lookup.checked_out or lookup.slot_owned;
                slot.restored_entry = lookup.entry_id;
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
        resetRestoredSlot(slot, "tail over the boundary limit");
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

    // Evict the hot cache to admit (#353). Here, not on the connection thread: the inference
    // thread is the sole mlx caller and the restore has already happened, so the entry this
    // request uses is the MRU one. The estimator is re-asked after every eviction.
    // `admitted_prefill_chunk` is the pre-eviction width (0 = no pass ran); the width is
    // re-asked after the pass against the live delta.
    var admitted_prefill_chunk: u32 = 0;
    var evicted_live_bytes: u64 = 0;
    if (scheduler_mod.prefill_admission_fits) |fits_fn| {
        if (slot.model.config) |cfg| {
            // Bills the request's own kv-quant scheme and vision chunking, not the process defaults.
            const Probe = struct {
                cfg: *const model_mod.ModelConfig,
                seq: usize,
                max_tokens: u32,
                kv_cfg: transformer_mod.KVQuantConfig,
                /// The prefix the hot cache restored and the capacity its buffers hold: already
                /// inside active memory, so billing them again invents a copy.
                warm_matched: u64,
                warm_capacity: u64,
                /// Only a checked-out restore is credited: a refcount share is copied by the first append.
                warm_will_donate: bool,
                enable_mtp: bool,
                fits: *const fn (*const model_mod.ModelConfig, usize, u32, transformer_mod.KVQuantConfig, u64, u64, bool, bool) bool,
                sch: *Scheduler,
                asks: *const Slot,
                /// What the allocator returned, not what the cache was billed for.
                back: *u64,
                fn call(ctx: ?*anyopaque) bool {
                    const self: *@This() = @ptrCast(@alignCast(ctx.?));
                    return self.fits(self.cfg, self.seq, self.max_tokens, self.kv_cfg, self.warm_matched, self.warm_capacity, self.warm_will_donate, self.enable_mtp);
                }
                /// Bytes the request still lacks; 1 where only the answer is known.
                fn missing(self: *@This()) u64 {
                    if (call(self)) return 0;
                    const short = scheduler_mod.prefill_admission_short orelse return 1;
                    return @max(1, short(self.cfg, self.seq, self.max_tokens, self.kv_cfg, self.warm_matched, self.warm_capacity, self.warm_will_donate, self.enable_mtp));
                }
                /// Whether the request fits, once old prompts of all models have left for it where they surely suffice.
                fn makeRoom(ctx: ?*anyopaque) bool {
                    const self: *@This() = @ptrCast(@alignCast(ctx.?));
                    while (true) {
                        const short = self.missing();
                        if (short == 0) return true;
                        const got = cache_budget.yieldCaches(self.sch, short, self.asks);
                        if (got == 0) return false;
                        self.back.* += got;
                    }
                }
            };
            const will_split = slot.cache.willSplitSharedPrefix(hot_matched);
            var probe = Probe{
                .cfg = cfg,
                .seq = slot.full_prompt.len,
                .max_tokens = slot.max_tokens,
                .kv_cfg = slot.cache.config,
                .warm_matched = hot_matched,
                .warm_capacity = if (will_split) @max(slot.cache.residentCapacityTokens(), slot.full_prompt.len) else slot.cache.residentCapacityTokens(),
                .warm_will_donate = hot_checked_out or will_split,
                .enable_mtp = slot.enable_mtp,
                .fits = fits_fn,
                .sch = sch,
                .asks = slot,
                .back = &evicted_live_bytes,
            };
            var fits = Probe.call(&probe);
            // The encoder cache is the cheapest memory to give back: a miss costs one encode.
            if (!fits) if (slot.model.vision_encoder) |ve| if (ve.emb_cache.bytes > 0) {
                log.info("[scheduler] prefill does not fit: dropping {d}MB of cached media embeddings\n", .{ve.emb_cache.bytes / (1024 * 1024)});
                ve.emb_cache.clear();
                fits = Probe.call(&probe);
            };
            // A resident video pack is memory its next request can reload: give it back before refusing.
            if (!fits) if (sch.registry.releaseMediaSets(sch.io, null) > 0) {
                log.info("[scheduler] prefill does not fit: released the resident media cache\n", .{});
                fits = Probe.call(&probe);
            };
            // A shared restore is billed a whole second copy; taking the entry over moves it instead.
            if (!fits and !hot_checked_out and !will_split and hot_matched > 0) if (slot.prefix_cache) |hc| {
                if (hc.checkoutRestored(@intFromPtr(slot), slot.full_prompt.len)) {
                    hot_checked_out = true;
                    probe.warm_will_donate = true;
                    fits = Probe.call(&probe);
                }
            };
            if (!fits) {
                // The width admission was billed at, read before anything is evicted.
                if (scheduler_mod.prefill_request_chunk) |pick_pre| {
                    admitted_prefill_chunk = pick_pre(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, probe.warm_matched, probe.warm_capacity, probe.warm_will_donate, probe.enable_mtp);
                }
                noteAwaited(sch, slot);
                // Per-model, off the slot: `sch.hot_prefix_cache` is whichever model loaded last.
                // Captured by pointer: a `|hc|` capture would evict from a stack copy.
                const report = if (slot.prefix_cache) |hc|
                    // Never evict the entry this request restored from: its buffers are shared.
                    hc.evictLruToAdmit(slot.full_prompt.len, &probe, Probe.makeRoom, true)
                else
                    prefix_cache_mod.EvictionReport{ .admitted = Probe.makeRoom(&probe) };
                publishHotCacheResidency(sch);
                evicted_live_bytes += report.bytes;
                fits = report.admitted;
                // A shared module restore is billed a whole second copy; taking its entry over moves it instead.
                // Billed before the entry goes (the pass above left nothing else to evict): while the slot shares
                // it, dropping it frees nothing.
                if (!fits and hot_matched > 0) if (module_binding) |binding| if (slot.prefix_cache.?.restoredModuleCapacity(binding, hot_matched)) |cap| if (cap >= slot.full_prompt.len) {
                    probe.warm_capacity = cap;
                    probe.warm_will_donate = true;
                    fits = Probe.makeRoom(&probe);
                    if (fits) fits = slot.prefix_cache.?.moveRestoredModule(binding, hot_matched);
                    if (fits) {
                        log.info("[hot-cache] module restore of {d} tokens took its entry over for admission (capacity {d})\n", .{ hot_matched, cap });
                        moved_capacity = cap;
                        publishHotCacheResidency(sch);
                    }
                };
                if (!fits and hot_matched > 0) if (module_binding) |binding| {
                    log.info("[hot-cache] module restore of {d} tokens dropped for admission; prefilling {d} tokens cold\n", .{ hot_matched, slot.full_prompt.len });
                    // The live state pins the buffers it shares with its entry. Drop it once.
                    try beginModulePrompt(slot, binding, slot.full_prompt, 0);
                    hot_matched = 0;
                    prefill_tokens = slot.full_prompt;
                    slot.restored_entry = 0;
                    probe.warm_matched = 0;
                    probe.warm_capacity = 0;
                    probe.warm_will_donate = false;
                    publishHotCacheResidency(sch);
                    // Dropping the restore can also unpin buffers shared with remaining entries.
                    const cold_report = slot.prefix_cache.?.evictLruToAdmit(slot.full_prompt.len, &probe, Probe.makeRoom, false);
                    evicted_live_bytes += cold_report.bytes;
                    fits = cold_report.admitted;
                    publishHotCacheResidency(sch);
                };
                if (!fits) {
                    const live_peers = scheduler_mod.liveDecodingCount(sch) + @intFromBool(sch.boundary_outer != null) + @as(usize, if (pr_group) |g| g.n else 0);
                    // A finished request shares its entry until the loop drains it.
                    if (live_peers > 0 or cache_budget.slotQueued(sch, null)) {
                        if (!slot.memory_hold_logged) {
                            slot.memory_hold_logged = true;
                            log.info("[admission] held: {d} tokens do not fit beside {d} live request(s); waiting for next wave\n", .{ slot.full_prompt.len, live_peers });
                        }
                        return error.PrefillHeldForMemory;
                    }
                    // Other work may have taken the prompts the guard counted on: idle models go, as it would have had them.
                    while (!fits and try scheduler_mod.loads.unloadIdle(sch, slot.model.id)) fits = Probe.makeRoom(&probe);
                }
                if (!fits) {
                    log.warn("[scheduler] prefill refused: {d} tokens do not fit even with an empty hot cache\n", .{slot.full_prompt.len});
                    if (scheduler_mod.prefill_admission_refused_log) |report_fn| {
                        slot.refused_bill = report_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, probe.warm_matched, probe.warm_capacity, probe.warm_will_donate, probe.enable_mtp);
                    }
                    // Not `error.OutOfMemory` (the MLX latch's name, a 503): this is a request the
                    // machine cannot hold, a named 400.
                    return error.PrefillDoesNotFit;
                }
            }
        }
    }

    // The prefill width for this request, chosen after the admission pass evicted. Falls
    // back to the load-time pin without the hook or the arch opt-in.
    const req_prefill_chunk: u32 = if (slot.model.config) |cfg| blk: {
        const pin = cfg.pinned_prefill_chunk;
        const pick = scheduler_mod.prefill_request_chunk orelse break :blk pin;
        const will_split = slot.cache.willSplitSharedPrefix(hot_matched);
        const reasked = pick(
            cfg,
            slot.full_prompt.len,
            slot.max_tokens,
            slot.cache.config,
            hot_matched,
            if (moved_capacity > 0) moved_capacity else if (will_split) @max(slot.cache.residentCapacityTokens(), slot.full_prompt.len) else slot.cache.residentCapacityTokens(),
            moved_capacity > 0 or hot_checked_out or will_split,
            slot.enable_mtp,
        );
        const decision = postEvictionPrefillChunk(admitted_prefill_chunk, reasked);
        if (decision.widened) {
            log.info("[prefill] re-ask: width {d} -> {d} after the eviction pass returned {d} MB\n", .{ admitted_prefill_chunk, decision.width, evicted_live_bytes >> 20 });
        } else if (decision.moved) {
            log.warn("[prefill] re-ask: width {d} is NARROWER than the admitted {d} after the eviction pass returned {d} MB — memory moved between the two reads; the re-ask is the live reading, so it runs\n", .{ decision.width, admitted_prefill_chunk, evicted_live_bytes >> 20 });
        }
        break :blk decision.width;
    } else 0;

    // Seed the progress cell: time_ms starts HERE (queue wait and tokenization
    // excluded, llama.cpp semantics); counts before start_ns, release-ordered.
    if (slot.progress) |pc| {
        pc.total.store(@intCast(hot_matched + prefill_tokens.len), .release);
        pc.cached.store(@intCast(hot_matched), .release);
        pc.processed.store(@intCast(hot_matched), .release);
        pc.start_ns.store(@intCast(std.Io.Timestamp.now(slot.io, .boot).nanoseconds), .release);
    }
    // Chunk-boundary decode yields: the hook advances already-decoding
    // streams between this prefill's chunks. Ticks hosted here are billed
    // out of prefill_ns below (the decoding slots got the time).
    var interleave_ctx = InterleaveCtx{ .sch = sch, .slot = slot, .chunk_sw = io_util.Stopwatch.init(sch.io) };
    // Per-chunk prefill width context. Stack-scoped like `interleave_ctx`.
    var width_ctx = ChunkWidthCtx{
        .sch = sch,
        .cfg = slot.model.config,
        .kv_bits = @intCast(billedKvBits(slot.cache.config)),
    };
    const graphs_were = mlx.setCudaGraphs(mlx.prefillKeepsCudaGraphs());
    defer _ = mlx.setCudaGraphs(graphs_were);
    // What the request took from the cache; `hot_matched` also counts a shared start it reads and saves here.
    const restored = hot_matched;
    // Not where admission had to evict for this prompt: it billed no other state.
    if (admitted_prefill_chunk == 0) if (module_binding) |binding| if (sharedCut(sch, slot, binding, hot_matched)) |cut| {
        hot_matched = @intCast(try readSharedStart(sch, slot, binding, hot_matched, cut, .{
            .ctx = slot.ctx,
            .skip_lazy_preforward = true,
            .ssm_checkpoint_stride = cp_stride,
            .ssm_checkpoint_max = cp_max,
            .ssm_checkpoint_pos_offset = hot_matched,
            .pinned_prefill_chunk = companyPrefillChunk(req_prefill_chunk, scheduler_mod.decodingCount(sch) + liveStreams(sch)),
            .decode_share_width_cap = decodeShareAdmissionCap(scheduler_mod.liveDecodingCount(sch) + liveStreams(sch), prefillDecodeShare()),
            .chunk_width_hook = if (scheduler_mod.prefill_chunk_adapt != null) .{ .ctx = &width_ctx, .call = chunkWidthCb, .confirm = chunkWidenConfirmCb } else null,
            .adaptive_chunk_width = adaptiveChunkWidthFor(width_ctx.cfg),
            .cancel_flag = &slot.cancelled,
            .prefill_progress = if (publish_progress) &sch.inflight_prefill_tokens else null,
            .prefill_expected = if (publish_progress) &sch.inflight_prefill_expected else null,
            .progress_cell = slot.progress,
            .interleave_hook = .{ .ctx = &interleave_ctx, .call = interleaveDecodeTickCb },
        }));
        prefill_tokens = slot.full_prompt[hot_matched..];
        if (slot.progress) |pc| {
            pc.cached.store(@intCast(@min(restored, hot_matched)), .release);
            pc.processed.store(@intCast(hot_matched), .release);
        }
    };

    var write_through_ctx = WriteThroughCtx{ .slot = slot };
    // What this request's numerics read, and where live memory or another request moved its width off the pin.
    if (slot.model.config) |cfg| repro.logLine(cfg.repro_inputs, .{
        .planned = if (cfg.pinned_prefill_chunk > 0) cfg.pinned_prefill_chunk else req_prefill_chunk,
        .width = companyPrefillChunk(req_prefill_chunk, scheduler_mod.decodingCount(sch) + liveStreams(sch)),
        .kv_bits = @intCast(billedKvBits(slot.cache.config)),
        .repeats = slot.sampling.repeats(),
        .seed = slot.sampling.seed,
        .spec = if (use_dflash) .dflash else if (use_mtp) .mtp else if (use_drafter) .drafter else if (use_pld) .pld else .off,
        .solo_rounds = @import("batching/verdict.zig").slotSingleFlight(sch.no_batched_decode, slot),
    });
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
    if (slot.prefix_cache) |hc| hc.donateCheckout(@intFromPtr(slot));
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
            .recall_loopback = slot.recall_loopback,
            .drafter_enabled = use_drafter,
            .drafter = if (use_drafter) slot.drafter else null,
            .drafter_block_size = slot.drafter_block_size,
            .dflash_enabled = use_dflash,
            .dflash = if (use_dflash) slot.dflash else null,
            .dflash_policy = use_dflash and generate_mod.Generator.dflashPolicyFor(slot.model.config.?, slot.dflash.?.config.isDflash2()),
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
            .mtp = if (use_mtp or dflash_mtp_standby) slot.mtp else null,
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
            .pinned_prefill_chunk = companyPrefillChunk(req_prefill_chunk, scheduler_mod.decodingCount(sch) + liveStreams(sch)),
            .decode_share_width_cap = promptLogprobsWidthCap(slot.prompt_logprobs, decodeShareAdmissionCap(scheduler_mod.liveDecodingCount(sch) + liveStreams(sch), prefillDecodeShare())),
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
            .prefill_progress = if (publish_progress) &sch.inflight_prefill_tokens else null,
            .prefill_expected = if (publish_progress) &sch.inflight_prefill_expected else null,
            .progress_cell = slot.progress,
            .interleave_hook = .{ .ctx = &interleave_ctx, .call = interleaveDecodeTickCb },
            .has_company = (scheduler_mod.liveDecodingCount(sch) + liveStreams(sch)) > 0,
            .prefill_rows = @import("batched/prefill_rows.zig").forSlot(slot),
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
    // it. Returned once here at the handover of a long prefill when no batch is decoding.
    if (slot.legacy_gen) |*g| {
        if (finish_mod.returnsPoolBeforeDecode(sch, slot.model.transformer, g.prompt_tokens)) {
            g.clearPoolBeforeDecode();
        }
    }
    // The conn thread's `cached_tokens` counted against `xfm.cache` (legacy
    // global cache) which the slot doesn't use. The slot's `cached_tokens`
    // is the hot-cache match (or 0 if the hot cache missed / isn't
    // configured) — those are the only tokens actually present in slot.cache
    // before this turn's prefill. With this override, slot.prompt_tokens
    // reports the full prompt length: gen.prompt_tokens (= prefill_tokens.len)
    // covers the un-cached tail, and `hot_matched` covers what came before it.
    slot.cached_tokens = @min(restored, hot_matched);
    slot.prompt_tokens = gen.prompt_tokens + hot_matched;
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

/// One rank's model for the shared-start tests: it holds the prompt it was handed and how far it read it.
const SharedFake = struct {
    const Self = @This();
    const Snap = struct { ids: []u32, pictures: u64 };
    /// A picture's place among the tokens.
    const picture = 9_999_999;
    const a = testing.allocator;
    prompt: []const u32 = &.{},
    capture: bool = false,
    ready: ?*Snap = null,
    n: usize = 0,
    read: usize = 0,
    /// The picture rows it ran, hashed in their order.
    pictures: u64 = 0,
    /// Refuses to go on inside a prompt, as a plugin in its exact mode does.
    whole: bool = false,
    /// Fails once to go on inside a prompt.
    hiccup: bool = false,

    fn get(m: *anyopaque) *Self {
        return @ptrCast(@alignCast(m));
    }
    fn snapOf(h: plugin_abi.Handle) *Snap {
        return @ptrCast(@alignCast(h.?));
    }
    fn make(ids: []const u32, pictures: u64) *Snap {
        const s = a.create(Snap) catch unreachable;
        s.* = .{ .ids = a.dupe(u32, ids) catch unreachable, .pictures = pictures };
        return s;
    }
    /// `from` and the rows of `media` that the pictures in `ids` take; null where there are fewer.
    fn see(from: u64, ids: []const u32, media: plugin_abi.Array) ?u64 {
        const k = std.mem.count(u32, ids, &.{picture});
        if (k == 0) return from;
        const rows = mlx.mlx_array_data_float32(.{ .ctx = media.ctx orelse return null }).?[0..mlx.mlx_array_size(.{ .ctx = media.ctx })];
        if (rows.len < 2 * k) return null;
        var key = from;
        for (0..k) |i| key = std.hash.Wyhash.hash(key, std.mem.sliceAsBytes(rows[2 * i ..][0..2]));
        return key;
    }
    fn on(_: *anyopaque) callconv(.c) bool {
        return true;
    }
    fn beginPrompt(m: *anyopaque, _: u32, prompt: plugin_abi.Span(u32), _: plugin_abi.Array, pos: u64, capture: bool) callconv(.c) plugin_abi.Verdict {
        const f = get(m);
        if (pos > 0 and pos != f.n) return .refuse(.failed, "not at that position");
        if (f.whole and pos > 0 and pos + 1 < prompt.len) return .refuse(.unsupported, "whole prompts only");
        if (f.hiccup and pos > 0 and pos + 1 < prompt.len) {
            f.hiccup = false;
            return .refuse(.failed, "once");
        }
        f.prompt = prompt.slice();
        f.n = @intCast(pos);
        if (pos == 0) f.pictures = 0;
        f.capture = capture;
        return .ok;
    }
    fn forward(m: *anyopaque, f: *const plugin_abi.Forward, _: *plugin_abi.ForwardOut) callconv(.c) plugin_abi.Verdict {
        const self = get(m);
        const ids = f.tokens.slice();
        if (f.positions.slice()[0] != self.n or !std.mem.eql(u32, ids, self.prompt[self.n..])) return .refuse(.failed, "wrong rows");
        const pictures = see(self.pictures, ids, f.media) orelse return .refuse(.failed, "a picture without its rows");
        if (self.capture) self.ready = make(self.prompt[0 .. self.prompt.len - 1], see(self.pictures, ids[0 .. ids.len - 1], f.media).?);
        self.pictures = pictures;
        self.n += ids.len;
        self.read += ids.len;
        return .ok;
    }
    fn snapshot(m: *anyopaque, _: u32, out: *plugin_abi.Handle) callconv(.c) plugin_abi.Verdict {
        out.* = get(m).ready;
        get(m).ready = null;
        return .ok;
    }
    fn describe(_: *anyopaque, h: plugin_abi.Handle, out: *plugin_abi.AuxSnapshotInfo) callconv(.c) plugin_abi.Verdict {
        out.* = .{ .n = snapOf(h).ids.len, .ids = .of(snapOf(h).ids), .prefix_key = 7 ^ snapOf(h).pictures };
        return .ok;
    }
    fn prefixKey(_: *anyopaque, ids: plugin_abi.Span(u32), media: plugin_abi.Array, out: *u64) callconv(.c) plugin_abi.Verdict {
        out.* = 7 ^ (see(0, ids.slice(), media) orelse return .refuse(.failed, "a picture without its rows"));
        return .ok;
    }
    fn restoreAt(m: *anyopaque, _: u32, h: plugin_abi.Handle, pos: u64) callconv(.c) plugin_abi.Verdict {
        get(m).n = @intCast(pos);
        get(m).pictures = snapOf(h).pictures;
        return .ok;
    }
    fn free(_: *anyopaque, h: plugin_abi.Handle) callconv(.c) void {
        a.free(snapOf(h).ids);
        a.destroy(snapOf(h));
    }
    fn bytes(_: *anyopaque, _: plugin_abi.Handle) callconv(.c) u64 {
        return 64;
    }
    fn fitsOnePrompt(_: *const model_mod.ModelConfig, prompt_len: usize, _: u32, _: transformer_mod.KVQuantConfig, _: u64, _: u64, _: bool, _: bool) bool {
        return prompt_len <= 9005;
    }
    const hooks: plugin_abi.AuxHooks = .{ .enabled = &on, .reserve = undefined, .commit = undefined, .begin_prompt = &beginPrompt, .prefix_key = &prefixKey, .snapshot = &snapshot, .describe = &describe, .restore_at = &restoreAt, .slice = undefined, .handoff = undefined, .free = &free, .bytes = &bytes, .import_plan = undefined, .export_arrays = undefined, .import_arrays = undefined };
    const cache_hooks: plugin_abi.CacheHooks = .{ .aux = &hooks };
};

/// Rank one of the shared-start tests: the served worker, run by rank zero's own sends.
const SharedRank = struct {
    const distributed = @import("cluster/distributed.zig");
    const wire = @import("../../sdk/util/wire.zig");
    worker: distributed.TensorWorker,
    held: tensor_prefix.Worker,
    msg: wire.Msg = undefined,
    /// The tokens of a step whose picture rows are still to come.
    ids: []const i32 = &.{},
    ack: ?wire.Msg = null,

    const vt: wire.Link.VTable = .{ .send_op = send, .send_now = body, .recv_op = recv, .recv_now = undefined };

    fn get(ctx: *const anyopaque) *SharedRank {
        return @ptrCast(@alignCast(@constCast(ctx)));
    }
    fn deliver(r: *SharedRank, ids: []const i32) !void {
        if (r.msg[0] != distributed.OP_PLUGIN_PREFIX) return r.worker.handle(r.msg, ids);
        r.ack = try r.held.accept(&r.worker, r.msg, ids, std.math.maxInt(u64));
    }
    fn send(ctx: *const anyopaque, m: wire.Msg, _: u32) !void {
        const r = get(ctx);
        r.msg = m;
        const begins = m[0] == distributed.OP_PLUGIN_PREFIX and m[1] == @backingInt(tensor_prefix.Op.begin);
        r.ids = &.{};
        if (!begins and try r.worker.payloadLen(m) == 0 and !r.pictured()) try r.deliver(&.{});
    }
    /// Whether picture rows follow the step's tokens.
    fn pictured(r: *const SharedRank) bool {
        return r.msg[0] == distributed.OP_PLUGIN_TP and r.msg[7] >> 2 != 0;
    }
    fn body(ctx: *const anyopaque, x: mlx.mlx_array, _: u32) !void {
        const r = get(ctx);
        if (mlx.mlx_array_dtype(x) != .int32) {
            r.worker.media = x;
            defer r.worker.media = .{};
            return r.deliver(r.ids);
        }
        const ids = mlx.mlx_array_data_int32(x).?[0..mlx.mlx_array_size(x)];
        if (r.pictured()) r.ids = ids else try r.deliver(ids);
    }
    fn recv(ctx: *const anyopaque, _: u32) !wire.Msg {
        defer get(ctx).ack = null;
        return get(ctx).ack.?;
    }
};

/// Both ranks of the shared-start tests around one cache.
const SharedPair = struct {
    const distributed = SharedRank.distributed;
    table: plugin_abi.ModelTable,
    parsed: @import("plugin/config.zig").Binding,
    ranks: [2]SharedFake,
    xfm: Transformer,
    there: Transformer,
    bounds: [2]plugin_driver.Bound,
    rank: SharedRank,
    peer: distributed.Peer,
    lm: std.meta.Child(@FieldType(Slot, "model")),

    fn open(p: *SharedPair) !void {
        const a = testing.allocator;
        p.table.name = .of("shared_fake");
        p.table.forward = &SharedFake.forward;
        p.table.release_slot = null;
        p.table.cache = &SharedFake.cache_hooks;
        p.parsed = .{ .table = &p.table, .parsed = .{ .caps = .{ .owns_decode_state = true, .whole_prompt_prefill = true, .images = true, .tensor_media = true } } };
        p.ranks = @splat(.{});
        p.xfm = try @import("modules/shell.zig").moduleShell(a, .{ .plugin = &p.parsed, .num_hidden_layers = 0, .hidden_size = 2, .image_token_id = SharedFake.picture }, mlx.mlx_default_cpu_stream_new());
        for (&p.bounds, &p.ranks) |*b, *r| b.* = .{ .table = &p.table, .model = r };
        p.there.plugin = &p.bounds[1];
        p.there.config = p.xfm.config;
        p.rank = .{
            .worker = .{ .allocator = a, .config = &p.xfm.config, .bound = &p.bounds[1], .s = p.xfm.s, .base = .{ .kv = &p.xfm.cache }, .limit = 4, .prefix = &p.rank.held },
            .held = .{ .xfm = &p.there, .allocator = a },
        };
        p.peer = .{ .mode = .tensor, .link = .{ .group = undefined, .rank = 0, .size = 2 }, .model = "", .split = null, .ready = true, .tensor_slots = 4, .mirror_prefix = true, .split_link = .{ .vt = &SharedRank.vt, .ctx = &p.rank, .rank = 0, .size = 2 } };
        p.bounds[0].dist_peer = &p.peer;
        p.xfm.plugin = &p.bounds[0];
        p.lm.transformer = &p.xfm;
        p.lm.config = &p.xfm.config;
    }

    fn close(p: *SharedPair) void {
        p.xfm.plugin = null;
        p.rank.worker.deinit();
        p.rank.held.deinit();
        p.xfm.deinit();
    }

    /// A request for `prompt` on rank zero, its KV cache the caller's to free.
    fn request(p: *SharedPair, slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache, prompt: []u32) !void {
        slot.model = &p.lm;
        slot.prefix_cache = hc;
        slot.cache = try KVCache.init(testing.allocator, 0);
        slot.moe_seq_offset = 0;
        slot.full_prompt = prompt;
        slot.vision_embeddings = null;
        slot.mrope_pos = null;
        slot.media = &.{};
        slot.has_tools = false;
        slot.skip_prefix_cache = false;
        slot.cache_variant = 0;
        slot.cache_key = 0;
        slot.session = 0;
        slot.module_start = null;
        slot.max_tokens = 16;
        slot.enable_mtp = false;
        slot.ctx = .{ .cache = &slot.cache, .moe_seq_offset = &slot.moe_seq_offset, .capture_hidden = null, .vision_embeddings = null, .ssm_entries = null };
    }
};

test "readSharedStart: the first prompt to share a start saves it on both ranks, the next one reads only its own rows" {
    const a = testing.allocator;
    const len = 9005;
    var prompts: [3][len]u32 = undefined;
    for (&prompts, 0..) |*p, k| for (p, 0..) |*id, i| {
        id.* = @intCast(if (i < 9000) i else 20000 + 10 * k + i);
    };
    // Shared with a saved prompt, the same in a full cache, with one that waits, rank 1 failing once to go on, and
    // a plugin that goes on from no cut, and no memory for a second state.
    for ([_]enum { saved, full, waiting, hiccup, whole, tight }{ .saved, .full, .waiting, .hiccup, .whole, .tight }) |case| {
        var pair: SharedPair = undefined;
        try pair.open();
        defer pair.close();
        const ranks = &pair.ranks;
        for (ranks) |*r| r.whole = case == .whole;
        ranks[1].hiccup = case == .hiccup;
        const over = case == .whole or case == .hiccup;
        const binding = prefix_cache_mod.ModuleBinding.init(&pair.xfm).?;
        var hc = prefix_cache_mod.HotPrefixCache.init(a, if (case == .full) 2 else 8);
        defer hc.deinit();
        var sch = @import("commit.zig").cacheScheduler(a);
        defer sch.pending.deinit(a);
        const fits_before = scheduler_mod.prefill_admission_fits;
        defer scheduler_mod.prefill_admission_fits = fits_before;
        scheduler_mod.prefill_admission_fits = if (case == .tight) &SharedFake.fitsOnePrompt else null;
        var slots: [3]Slot = undefined;
        for (&slots, &prompts) |*slot, *p| try pair.request(slot, &hc, p);
        defer for (&slots) |*slot| slot.cache.deinit();
        if (case == .waiting) try sch.pending.appendSlice(a, &.{ &slots[1], &slots[2] });

        const cuts = [3]?usize{ if (case == .waiting) 8960 else null, if (case == .waiting or case == .tight) null else 8960, null };
        const took = [3]usize{ 0, if (case == .waiting) 8960 else 0, if (case == .whole or case == .tight) 0 else 8960 };
        const held: usize = switch (case) {
            .saved, .waiting, .hiccup => 4,
            .full => 2,
            .whole, .tight => 3,
        };
        for (&slots, cuts, took) |*slot, want_cut, want_took| {
            if (std.mem.indexOfScalar(*Slot, sch.pending.items, slot)) |i| _ = sch.pending.orderedRemove(i);
            for (ranks) |*r| r.read = 0;
            const restored = try restoreModulePrompt(&sch, slot, binding);
            try testing.expectEqual(want_took, restored);
            const cut = sharedCut(&sch, slot, binding, restored);
            try testing.expectEqual(want_cut, cut);
            const at = if (cut) |c| try readSharedStart(&sch, slot, binding, restored, c, .{}) else restored;
            if (cut) |c| try testing.expectEqual(if (over) 0 else c, at);
            // The rest, as the generator reads it.
            const rest = mlx.mlx_array_new_data(slot.full_prompt[at..].ptr, &.{ 1, @intCast(len - at) }, 2, .int32);
            defer _ = mlx.mlx_array_free(rest);
            slot.ctx.no_logits = true;
            _ = mlx.mlx_array_free(try pair.xfm.forwardWith(&slot.ctx, rest));
            slot.module_boundary = commitModuleBoundary(slot, slot.full_prompt, slot.ctx.plugin_slot, binding, &hc);
            try testing.expect(slot.module_boundary != null);
            // The token after a cut runs with the start and with the rest.
            const again: usize = if (cut) |c| (if (over) c + 1 else 1) else 0;
            for (ranks) |r| try testing.expectEqual(len - restored + again, r.read);
            try testing.expectEqual(hc.entryCount(), pair.rank.held.held.count());
        }
        try testing.expectEqual(held, hc.entryCount());
        // A cut one token short of a prompt's last would leave no boundary to save.
        slots[0].full_prompt = prompts[0][0..8962];
        try testing.expectEqual(@as(?usize, if (case == .whole or case == .tight) null else 8704), sharedCut(&sch, &slots[0], binding, 0));
        if (case == .full) continue;
        // An answer of padding alone takes back what its request saved.
        const cutter = &slots[if (case == .waiting) 0 else 1];
        cutter.was_pad_only = true;
        cutter.legacy_gen = @as(generate_mod.Generator, undefined);
        cutter.legacy_gen.?.generated_ids = .empty;
        defer cutter.legacy_gen.?.generated_ids.deinit(a);
        try cutter.legacy_gen.?.generated_ids.appendSlice(a, &.{ 0, 0 });
        @import("commit.zig").settleSlotCache(&sch, cutter, false);
        try testing.expectEqual(@as(usize, 2), hc.entryCount());
        try testing.expectEqual(hc.entryCount(), pair.rank.held.held.count());
        try testing.expect(!pair.peer.failed);
    }
}

/// Requests whose prompts hold pictures, served one after the other on both ranks from one cache.
const Gallery = struct {
    const commit = @import("commit.zig");
    const Picture = struct { at: u32, key: u64, rows: []const [2]f32 };

    pair: SharedPair,
    hc: prefix_cache_mod.HotPrefixCache,
    sch: Scheduler,

    fn open(g: *Gallery) !void {
        try g.pair.open();
        g.hc = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 8);
        g.sch = commit.cacheScheduler(testing.allocator);
    }
    fn close(g: *Gallery) void {
        g.sch.pending.deinit(testing.allocator);
        g.hc.deinit();
        g.pair.close();
    }

    const Served = struct { held: usize, cut: ?usize, saved: bool };

    /// Serves `prompt` with `pictures` in it. Both ranks read what was not held and end on the rows of this request's own
    /// pictures. `stray`: rank one's state is of other rows.
    fn ask(g: *Gallery, prompt: []u32, pictures: []const Picture, stray: bool) !Served {
        const a = testing.allocator;
        var values: std.ArrayList([2]f32) = .empty;
        defer values.deinit(a);
        var spans: std.ArrayList(prefix_cache_mod.MediaSpan) = .empty;
        defer spans.deinit(a);
        for (pictures) |p| {
            @memset(prompt[p.at..][0..p.rows.len], SharedFake.picture);
            try values.appendSlice(a, p.rows);
            try spans.append(a, .{ .start = p.at, .key = p.key });
        }
        const rows = mlx.mlx_array_new_data(values.items.ptr, &.{ 1, @intCast(values.items.len), 2 }, 3, .float32);
        defer _ = mlx.mlx_array_free(rows);

        const binding = prefix_cache_mod.ModuleBinding.init(&g.pair.xfm).?;
        var slot: Slot = undefined;
        try g.pair.request(&slot, &g.hc, prompt);
        defer slot.cache.deinit();
        defer plugin_settle.release(&g.pair.xfm, &slot.ctx);
        slot.media = spans.items;
        slot.vision_embeddings = if (pictures.len > 0) rows else null;
        slot.ctx.vision_embeddings = slot.vision_embeddings;
        for (&g.pair.ranks) |*r| r.read = 0;
        const held = try restoreModulePrompt(&g.sch, &slot, binding);
        const cut = sharedCut(&g.sch, &slot, binding, held);
        const at = if (cut) |c| try readSharedStart(&g.sch, &slot, binding, held, c, .{}) else held;
        slot.ctx.vision_splice_offset = std.mem.count(u32, prompt[0..at], &.{SharedFake.picture});
        try readWhole(&slot, prompt[at..]);
        const want = SharedFake.see(0, prompt, .{ .ctx = rows.ctx }).?;
        for (g.pair.ranks) |r| {
            try testing.expectEqual(prompt.len - held + @intFromBool(cut != null), r.read);
            try testing.expectEqual(want, r.pictures);
        }
        if (stray) if (g.pair.ranks[1].ready) |s| {
            s.pictures ^= 1;
        };
        const boundary = commitModuleBoundary(&slot, prompt, slot.ctx.plugin_slot, binding, &g.hc);
        try testing.expectEqual(g.hc.entryCount(), g.pair.rank.held.held.count());
        try testing.expect(!g.pair.peer.failed);
        return .{ .held = held, .cut = cut, .saved = boundary != null and boundary.?.entry_id != 0 };
    }
};

test "a chat with pictures goes on from its saved state on both ranks, and no other picture under its text does" {
    // Bar: the next turn reads its new tokens alone; with any other picture it reads all but the text in front of them,
    // which is saved for the one after it.
    const one = [_][2]f32{ .{ 1, 2 }, .{ 3, 4 }, .{ 5, 6 } };
    const two = [_][2]f32{ .{ 7, 8 }, .{ 9, 10 } };
    const other = [_][2]f32{ .{ 7, 8 }, .{ 9, 11 } };
    const len = 9005;
    const first = [_]Gallery.Picture{ .{ .at = 5000, .key = 1, .rows = &one }, .{ .at = 7000, .key = 2, .rows = &two } };
    const Case = struct { pictures: []const Gallery.Picture, asks: usize = len + 100, kept: bool = false };
    for ([_]Case{
        .{ .pictures = &first, .kept = true },
        // One more behind what is saved.
        .{ .pictures = &(first ++ [_]Gallery.Picture{.{ .at = len + 20, .key = 3, .rows = &two }}), .kept = true },
        .{ .pictures = &.{ .{ .at = 5000, .key = 4, .rows = &one }, first[1] } },
        .{ .pictures = &.{ first[0], .{ .at = 7000, .key = 5, .rows = &other } } },
        // Only words that are saved, about it.
        .{ .pictures = &.{ first[0], .{ .at = 7000, .key = 5, .rows = &other } }, .asks = len - 10 },
        // One value of a row, under the pixels the cache compares.
        .{ .pictures = &.{ first[0], .{ .at = 7000, .key = 2, .rows = &other } } },
        .{ .pictures = first[1..] },
        .{ .pictures = &.{} },
    }) |c| {
        var g: Gallery = undefined;
        try g.open();
        defer g.close();
        var text: [len + 100]u32 = undefined;
        for (&text, 0..) |*id, i| id.* = @intCast(i);
        const start = try g.ask(text[0..len], &first, false);
        try testing.expect(start.held == 0 and start.cut == null and start.saved);

        for (first) |p| for (text[p.at..][0..p.rows.len], p.at..) |*id, i| {
            id.* = @intCast(i);
        };
        const next = try g.ask(text[0..c.asks], c.pictures, false);
        try testing.expectEqual(@as(usize, if (c.kept) len - 1 else 0), next.held);
        try testing.expectEqual(@as(?usize, if (c.kept) null else 4864), next.cut);
        try testing.expect(next.saved);
        // Yet another picture, in a text that leaves the others behind it.
        for (text[5000..], 5000..) |*id, i| id.* = @intCast(if (i < 6000) i else 50_000 + i);
        const later = try g.ask(text[0..9000], &.{.{ .at = 5000, .key = 6, .rows = &other }}, false);
        try testing.expectEqual(@as(usize, if (c.kept) 0 else 4864), later.held);
        try testing.expectEqual(@as(?usize, if (c.kept) 4864 else null), later.cut);
    }

    // Two that wait with the very same words, each about its own picture.
    var g: Gallery = undefined;
    try g.open();
    defer g.close();
    var text: [len]u32 = undefined;
    for (&text, 0..) |*id, i| id.* = if (i == 5000) SharedFake.picture else @intCast(i);
    var spans = [2][1]prefix_cache_mod.MediaSpan{ .{.{ .start = 5000, .key = 1 }}, .{.{ .start = 5000, .key = 2 }} };
    const rows = mlx.mlx_array_new_float(1);
    defer _ = mlx.mlx_array_free(rows);
    var slots: [2]Slot = undefined;
    for (&slots, &spans) |*slot, *s| {
        try g.pair.request(slot, &g.hc, &text);
        slot.media = s;
        slot.vision_embeddings = rows;
    }
    defer for (&slots) |*slot| slot.cache.deinit();
    try g.sch.pending.append(testing.allocator, &slots[1]);
    try testing.expectEqual(4864, sharedCut(&g.sch, &slots[0], prefix_cache_mod.ModuleBinding.init(&g.pair.xfm).?, 0));
}

test "a worker that ran other picture rows than rank zero keeps no copy, and rank zero none either" {
    for ([_]bool{ false, true }) |stray| {
        var g: Gallery = undefined;
        try g.open();
        defer g.close();
        var text: [9005]u32 = undefined;
        for (&text, 0..) |*id, i| id.* = @intCast(i);
        const served = try g.ask(&text, &.{.{ .at = 5000, .key = 1, .rows = &.{ .{ 1, 2 }, .{ 3, 4 } } }}, stray);
        try testing.expectEqual(!stray, served.saved);
        try testing.expectEqual(@as(usize, if (stray) 0 else 1), g.hc.entryCount());
    }
}

test "a prompt takes the room of another model's old prompts, the oldest first, and the guard and the prefill agree" {
    const TwoModels = @import("cache/budget.zig").TwoModels;
    const admit = @import("admission/admit.zig");
    const MIB = TwoModels.MIB;
    admit.installSchedulerHooks(true);
    defer admit.installSchedulerHooks(false);
    var tok = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer.initEmptyForTests(testing.allocator, .byte_level_bpe);
    defer tok.deinit();
    const ids = TwoModels.prompt(4096, 100_000);
    const Case = struct { short: u64, fits: bool = true, answered: bool = false, fork: bool = false, a: []const u32 = &.{3000}, b: ?[]const u32 };
    for ([_]usize{ 1, 0 }) |current| for ([_]Case{
        .{ .short = 0, .b = &.{ ids[0], 2000, 4000 } },
        .{ .short = 40, .b = &.{4000} },
        .{ .short = 70, .b = &.{} }, // requests in line go on from 3000 and, behind it, 4000
        .{ .short = 100, .answered = true, .a = &.{}, .b = &.{} }, // one that is over still shares 4000
        .{ .short = 100, .a = &.{}, .b = &.{} },
        .{ .short = 110, .fits = false, .a = &.{}, .b = &.{ ids[0], 2000, 4000 } },
        // Of two prompts that share a frozen start only one is sure to come back: its own leave one by one until the rest suffices.
        .{ .short = 108, .fork = true, .a = &.{}, .b = &.{} },
        .{ .short = 90, .a = &.{}, .b = null }, // its old prompts are not to be had any more, but the model is idle
    }) |c| {
        var t: TwoModels = .{};
        try t.init(current);
        defer t.deinit();
        var xfm = try @import("modules/shell.zig").moduleShell(testing.allocator, t.cfg[0], mlx.mlx_default_cpu_stream_new());
        defer xfm.deinit();
        t.model[0].transformer = &xfm;
        defer t.model[0].transformer = null;
        t.model[0].tokenizer = &tok;
        defer t.model[0].tokenizer = null;
        t.model[1].refcount.store(@intFromBool(c.b != null), .release); // busy: only its old prompts can go
        try t.sch.pending.append(testing.allocator, try t.request(0, &TwoModels.prompt(600, 3000)));
        if (c.b != null) try t.sch.pending.append(testing.allocator, try t.request(1, &TwoModels.prompt(600, 4000)));
        try t.save(1, ids[0], 32, 40_000); // the other model's prompt with these ids serves this one nothing
        try t.save(1, 2000, 32, 30_000);
        try t.save(0, 3000, 8, 20_000);
        try t.save(1, 4000, 32, 10_000);
        if (c.fork) {
            try t.save(0, 5000, 8, 5_000);
            const own = t.model[0].prefix_cache.?.entries.items;
            @memcpy(own[1].tokens[0..300], own[0].tokens[0..300]);
            own[1].snapshot.entries[0].prefix_len = 300;
        }
        const need = admit.prefillAdmissionBill(&t.cfg[0], ids.len, 16, .dense, null, .{}).needed;
        t.leaveFree(need - c.short * MIB);
        var bill: admit.AdmissionBill = .{};
        try testing.expectEqual(c.fits, admit.admitPrompt(&t.cfg[0], "a", &ids, 16, .dense, false, 0, &bill));
        const slot = try t.request(0, &ids);
        defer slot.deinit();
        // Past the memory check a cancelled request ends before its first forward.
        slot.cancelled.store(true, .release);
        if (c.b == null or c.answered) {
            const entries = t.model[1].prefix_cache.?.entries.items;
            for (entries) |*e| e.checked_out_by = if (c.answered) null else 1;
            // Its last request is over, but the loop has not freed the slot, which points into its cache.
            const over = try t.request(1, &.{1});
            try t.sch.cleanup_queue.append(testing.allocator, over);
            entries[2].saved_by = @intFromPtr(over);
            try testing.expectError(error.PrefillHeldForMemory, runPrefill(&t.sch, slot));
            try testing.expect(t.model[1].state == .ready);
            _ = scheduler_mod.loop.drainSideQueues(&t.sch);
        }
        try testing.expectError(if (c.fits) error.Cancelled else error.PrefillDoesNotFit, runPrefill(&t.sch, slot));
        if (c.b) |b| try t.expectHeld(1, b) else try testing.expect(t.model[1].state == .unloaded);
        try t.expectHeld(0, c.a);
    };
}
