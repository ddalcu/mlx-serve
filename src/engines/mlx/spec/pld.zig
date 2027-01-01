//! Prompt-lookup decoding (PLD) rounds.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const transformer_mod = @import("../transformer.zig");
const plugin_driver = @import("../plugin/driver.zig");
const plugin_abi = @import("../../../abi/plugin.zig");
const log = @import("../../../sdk/util/log.zig");
const pld_index = @import("../../../sdk/spec/pld_index.zig");
const SSMCacheEntrySnapshot = transformer_mod.SSMCacheEntrySnapshot;
const ssmSnapshot = transformer_mod.ssmSnapshot;
const ssmSnapshotDeinit = transformer_mod.ssmSnapshotDeinit;
const ssmRestore = transformer_mod.ssmRestore;
const Generator = @import("../generate/generator.zig").Generator;
const Drafts = @import("../../../host/metrics/metrics.zig").Drafts;
const RUNTIME_GATE_MIN_PER_DRAFT_RATE = @import("gates.zig").RUNTIME_GATE_MIN_PER_DRAFT_RATE;
const SPEC_REENABLE_INTERVAL = @import("gates.zig").SPEC_REENABLE_INTERVAL;
const YIELD_GATE_MIN_YIELD = @import("gates.zig").YIELD_GATE_MIN_YIELD;
const capAcceptedForTokenBudget = @import("verify.zig").capAcceptedForTokenBudget;
const pldOneHotRow = @import("../sampling/spec_sampling.zig").pldOneHotRow;
const probAt = @import("../sampling/spec_sampling.zig").probAt;
const probsAtLastPos = @import("../sampling/spec_sampling.zig").probsAtLastPos;
const runtimeGateShouldDisable = @import("gates.zig").runtimeGateShouldDisable;
const sampleFromProbs = @import("../sampling/spec_sampling.zig").sampleFromProbs;
const sampleResidual = @import("../sampling/spec_sampling.zig").sampleResidual;
const specDecodeUnsupported = @import("verify.zig").specDecodeUnsupported;
const specShouldReenable = @import("gates.zig").specShouldReenable;
const verifyArgmax = @import("verify.zig").verifyArgmax;
const yieldGateShouldDisable = @import("gates.zig").yieldGateShouldDisable;
const recall_mod = @import("recall.zig");


const PldRollback = enum { gdn_truncate, pure_attn_truncate, snapshot };

fn pldRollbackStrategyFor(
    owns_module_state: bool,
    has_aux_cache: bool,
    config: *const @import("../../../sdk/config/model.zig").ModelConfig,
    has_gdn_positions: bool,
    ctx: *const transformer_mod.ForwardCtx,
) PldRollback {
    if (owns_module_state or has_aux_cache) return .snapshot;
    if (config.slidingRing() or (config.has_sliding_window and config.sliding_window > 0)) return .snapshot;
    if (ctx.mrope_pos != null or ctx.vision_embeddings != null or ctx.capture_hidden != null or ctx.capture_hidden_all != null) return .snapshot;
    for (ctx.cache.entries) |e| {
        if (e.initialized and e.keep > 0) return .snapshot;
    }
    if (ctx.ssm_entries) |entries| {
        const is_gdn = entries.len > 0 and config.linear_num_value_heads > 0 and
            config.isLinearLayer(0) and has_gdn_positions;
        return if (is_gdn) .gdn_truncate else .snapshot;
    }
    return .pure_attn_truncate;
}

/// Chooses the verify-round rollback path before `forwardWith` runs so truncate-capable
/// models avoid holding a second refcount on the live KV buffers (enabling in-place donation).
fn pldRollbackStrategy(
    xfm: *const transformer_mod.Transformer,
    ctx: *const transformer_mod.ForwardCtx,
) PldRollback {
    const has_aux = if (xfm.plugin) |b|
        b.table.cache.size >= @sizeOf(plugin_abi.CacheHooks) and b.table.cache.aux != null
    else
        false;
    const has_gdn_positions = xfm.moe_layers != null or plugin_driver.positionsOf(xfm) == .gdn;
    return pldRollbackStrategyFor(xfm.ownsModuleDecodeState(), has_aux, &xfm.config, has_gdn_positions, ctx);
}

/// Evaluates greedy draft acceptance and selects the correction/bonus token from collective argmax ids.
fn matchGreedyVerifyIds(
    greedy_ids: []const i32,
    draft: []const u32,
    completion_tokens: u32,
    max_tokens: u32,
) struct { accepted: u32, full_accept: bool, next_token: u32 } {
    var accepted: u32 = 0;
    for (draft, 0..) |d, i| {
        if (@as(u32, @intCast(greedy_ids[i])) != d) break;
        accepted += 1;
    }
    accepted = capAcceptedForTokenBudget(accepted, completion_tokens, max_tokens);
    return .{
        .accepted = accepted,
        .full_accept = accepted == draft.len,
        .next_token = @intCast(greedy_ids[accepted]),
    };
}

/// Selects the source slice that `initWithOptions` will dupe into
/// `prompt_ids_owned`. When `lookup_prompt` is non-null it wins (server
/// cache-reuse path: full original prompt for PLD lookup); otherwise the
/// caller's `prompt_ids` is used (back-compat path).
pub fn pickLookupPromptSource(prompt_ids: []const u32, lookup_prompt: ?[]const u32) []const u32 {
    return lookup_prompt orelse prompt_ids;
}

/// Result of one `nextPld` step. Yields 1..=(1+max_draft_len) tokens.
/// Caller owns `tokens` (must `allocator.free` it).
pub const PldStepResult = struct {
    /// Tokens to emit this step (always at least the already-decided t1).
    /// On a full-accept, contains [t1, ...all_drafts]. On partial accept j,
    /// contains [t1, draft[0..j]] (the corrected fallback is stored as the
    /// generator's pending `next_token_id`, NOT included here — same
    /// "pending becomes next-step's first" convention as `nextDrafter`).
    tokens: []const u32,
    /// Number of *drafted* tokens accepted (not counting t1). 0..=draft_len.
    accepted_tokens: u32,
    /// Whether n-gram lookup found a candidate this step. False means PLD
    /// degraded to a single regular forward (no speculative work done).
    used_lookup: bool,
    /// As `DrafterStepResult.drafts`.
    drafts: Drafts = .{},
};

pub fn nextPld(
    self: *Generator,
    allocator: std.mem.Allocator,
    draft_len: u32,
    key_len: u32,
) !?PldStepResult {
    if (self.done) return null;
    // Init never armed PLD for this generator (the deepseek_v4 chokepoint
    // guard, or a caller that simply didn't ask). The dispatching caller's
    // flag alone must never put a verify forward through the trunk — on
    // dsv4 the verify appends draft tokens into module-owned state that
    // the KV snapshot rollback cannot restore (the mangled-DSML
    // corruption). Unlike `spec_disabled_runtime` below this is permanent:
    // no re-enable check can ever resurrect it.
    if (!self.pld_enabled) {
        const tok_opt = try self.next(allocator);
        if (tok_opt == null) return null;
        const tokens = try allocator.alloc(u32, 1);
        tokens[0] = tok_opt.?;
        return PldStepResult{
            .tokens = tokens,
            .accepted_tokens = 0,
            .used_lookup = false,
        };
    }
    // Release-enforced guard (issue #97): PLD cannot honor a grammar
    // constraint or logprobs. These were std.debug.asserts, compiled out in
    // ReleaseFast; fail loud instead of streaming off-schema output if a
    // dispatch bug ever routes such a request here.
    if (specDecodeUnsupported(self.sampling, self.logprobs_n)) return error.SpecDecodeUnsupported;

    // Runtime acceptance gate: if a prior step set the flag, fall back
    // to the regular `next()` path. Under v2, PLD's exit invariant has
    // `t1 NOT in cache` (matches `nextDrafter`) — `next()`'s transition
    // shim seeds `pending_logits` synchronously via `forward([t1])` when
    // it sees `!has_pending_logits and !has_pending_token`. So the
    // hand-off works even though pending state is empty.
    if (self.spec_disabled_runtime) {
        self.disabled_steps += 1;
        // Periodic re-enable check: when the generated tail turns
        // repetitive (file/tool echo after a novel preamble), PLD pays
        // again. Drain the `next()` pipeline back to the spec entry
        // invariant; the drained token (if any) is this step's emit and
        // speculation resumes on the following call.
        if (self.disabled_steps % SPEC_REENABLE_INTERVAL == 0) reenable: {
            const gen = self.generated_ids.items;
            const prompt_toks = self.prompt_ids_owned;
            const committed_check = try allocator.alloc(u32, prompt_toks.len + gen.len);
            defer allocator.free(committed_check);
            @memcpy(committed_check[0..prompt_toks.len], prompt_toks);
            @memcpy(committed_check[prompt_toks.len..], gen);
            //if (log.isDebug()) {
            //    const dbg_frac = pld_index.tailMatchFraction(committed_check, @min(SPEC_REENABLE_WINDOW, gen.len), 3);
            //    log.debug("  pld re-enable check: disabled_steps={d} gen={d} tail_match={d:.2}\n", .{ self.disabled_steps, gen.len, dbg_frac });
            //}
            if (!specShouldReenable(committed_check, gen.len)) break :reenable;
            switch (try self.drainPipelineForSpec(allocator)) {
                .stay_disabled => break :reenable,
                .stopped => return null,
                .already_clean => {
                    //log.info("  pld=re-enabled (generated tail turned repetitive after {d} disabled steps)\n", .{self.disabled_steps});
                    self.spec_disabled_runtime = false;
                    self.disabled_steps = 0;
                    self.yield_steps = 0;
                    self.yield_accepted = 0;
                    // Invariant already holds — fall through to the
                    // enabled flow below in this same call.
                },
                .drained => |drained_tok| {
                    //log.info("  pld=re-enabled (generated tail turned repetitive after {d} disabled steps)\n", .{self.disabled_steps});
                    self.spec_disabled_runtime = false;
                    self.disabled_steps = 0;
                    self.yield_steps = 0;
                    self.yield_accepted = 0;
                    const tokens = try allocator.alloc(u32, 1);
                    tokens[0] = drained_tok;
                    return PldStepResult{
                        .tokens = tokens,
                        .accepted_tokens = 0,
                        .used_lookup = false,
                    };
                },
            }
        }
        if (self.spec_disabled_runtime) {
            const tok_opt = try self.next(allocator);
            if (tok_opt == null) return null;
            const tokens = try allocator.alloc(u32, 1);
            tokens[0] = tok_opt.?;
            return PldStepResult{
                .tokens = tokens,
                .accepted_tokens = 0,
                .used_lookup = false,
            };
        }
    }

    // A forced commit (a tool call's name window) leaves its last token in the cache with the successor's logits
    // pending: drain to the entry invariant below, or this round forwards that token twice.
    if (self.has_pending_logits) switch (try self.drainPipelineForSpec(allocator)) {
        .drained => |t| return PldStepResult{ .tokens = try allocator.dupe(u32, &.{t}), .accepted_tokens = 0, .used_lookup = false },
        .stopped => return null,
        .already_clean, .stay_disabled => unreachable, // pending logits always drain
    };

    if (try self.checkStop()) return null; // t1 is this block's first emit: stop before drafting

    const xfm = self.xfm;
    const s = xfm.s;

    // ── INVARIANT going INTO this call (mirrors `nextDrafter`) ──
    //   cache.step = prompt_len + tokens_emitted   (NOT + 1)
    //   t1 = next_token_id (= "this step's first emit"); NOT in cache yet.
    //   pending_logits / pending_token are empty (init's PLD branch and
    //   every nextPld exit leave them empty under v2).
    //
    // Cold path (no n-gram match): forward([t1]) length 1 advances cache
    // by 1, produces logits at position +1 → sample lookahead → emit t1,
    // set next_token_id = lookahead. Loses A's lazy pipeline overlap on
    // cold steps; the prompt-time n-gram gate disables PLD on novel
    // content where cold-path dominates.
    //
    // Verify path: input = `[t1, draft[0..m-1]]` length 1+m. Walk
    // verify_logits[i] vs draft[i] for i=0..m-1; full accept commits 1+m
    // tokens and exits with cache at prompt_len + TE_new (no post-step
    // forward — that is the per-step saving over v1).
    const t1: u32 = self.next_token_id;

    // Cap draft_len so the verify forward stays a small fixed cost.
    const max_draft: u32 = @min(draft_len, 15);
    const klen: u32 = @max(@as(u32, 1), key_len);

    // ── Phase 1: Lookup ──
    // committed = prompt + generated_ids + [t1]. Key = trailing klen tokens
    // (ends at t1). The lookup returns candidates for "what comes after t1".
    const prompt = self.prompt_ids_owned;
    const generated = self.generated_ids.items;
    const total_len = prompt.len + generated.len + 1;

    var committed = try allocator.alloc(u32, total_len);
    defer allocator.free(committed);
    @memcpy(committed[0..prompt.len], prompt);
    @memcpy(committed[prompt.len .. prompt.len + generated.len], generated);
    committed[total_len - 1] = t1;

    var draft_slice: ?[]const u32 = null;
    if (klen <= total_len - 1) {
        const key_start = total_len - klen;
        const key = committed[key_start..total_len];
        const lookup = pld_index.PldLookup{ .committed = committed, .key_len = klen };
        draft_slice = lookup.findMatch(key, max_draft);
    }
    if (draft_slice) |d| {
        if (d.len == 0) draft_slice = null;
    }

    // ── Phase 1b: Recall ──
    // The in-context lookup found nothing; ask the persistent record of what
    // earlier requests read and wrote (sdk/recall). Priced by landing rate, so
    // a cold or noisy record stops proposing by itself; the copy is verified
    // below exactly like an in-context draft — replies stay byte-identical.
    var recall_used = false;
    var recall_proposed: i64 = 0;
    if (draft_slice == null) {
        if (self.recallAsk(committed, max_draft)) |copy| {
            draft_slice = copy;
            recall_used = true;
            recall_proposed = @intCast(copy.len);
        }
    }

    const stochastic = self.sampling.temperature > 0.01;

    // ── Phase 2: Cold path (no n-gram match) ──
    // Forward([t1]) length 1: cache.step += 1, produces logits at that
    // position. Sample the lookahead, emit t1, set next_token_id =
    // lookahead. Cache exits at prompt_len + TE_new where TE_new = TE + 1.
    if (draft_slice == null) {
        const t1_i32: i32 = @intCast(t1);
        const t1_shape = [_]c_int{ 1, 1 };
        const t1_input = mlx.mlx_array_new_data(&t1_i32, &t1_shape, 2, .int32);
        defer _ = mlx.mlx_array_free(t1_input);

        const cold_logits = try xfm.forwardWith(&self.ctx, t1_input); // cache.step += 1
        defer _ = mlx.mlx_array_free(cold_logits);

        const lazy = self.sampleLazy(cold_logits);
        try mlx.check(mlx.mlx_array_eval(lazy));
        var lv: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&lv, lazy));
        _ = mlx.mlx_array_free(lazy);
        const new_t1: u32 = @intCast(lv);

        try self.generated_ids.append(allocator, t1);
        self.advanceStep(1);
        self.next_token_id = new_t1;

        // Yield gate: cold steps pay the unpipelined forward; if the
        // workload isn't yielding accepted drafts to pay for it, fall
        // back to the pipelined `next()` (re-enable check above can
        // bring PLD back when the tail turns repetitive).
        self.yield_steps += 1;
        if (yieldGateShouldDisable(self.yield_steps, self.yield_accepted)) {
            log.info(
                "  pld=disabled (yield gate: {d} drafted tokens over {d} steps < {d:.2}/step)\n",
                .{ self.yield_accepted, self.yield_steps, YIELD_GATE_MIN_YIELD },
            );
            self.spec_disabled_runtime = true;
            self.disabled_steps = 0;
        }

        if (self.recall) |*rd| rd.noteHead(1); // a cold round lands one token

        const tokens = try allocator.alloc(u32, 1);
        tokens[0] = t1;
        return PldStepResult{
            .tokens = tokens,
            .accepted_tokens = 0,
            .used_lookup = false,
        };
    }

    const draft = draft_slice.?;
    const m: u32 = @intCast(draft.len);

    // ── Phase 3: Rollback anchors + snapshots (KV only when needed, SSM, moe_seq_offset) ──
    // Cache enters at cache.step = prompt_len + TE.
    //
    // `.snapshot` takes a KV snapshot for caches that cannot safely rewind via `truncate`
    // (sliding rings, `keep > 0`, plugin `aux`, M-RoPE/vision/hidden-capture, non-GDN SSM).
    // `.pure_attn_truncate` and `.gdn_truncate` skip `KVCache.snapshot()` so MLX `slice_update`
    // can donate KV buffers in-place during verify; `.gdn_truncate` still keeps `ssm_snaps` so
    // any verify arm that leaves `spec_state_seq` null degrades cleanly to KV truncate + SSM
    // restore + replay.
    //
    // On a GatedDeltaNet trunk the verify forward CAPTURES per-position SSM/conv state
    // (`capture_ssm_seq`), so partial accept slices that capture + truncates KV without
    // re-forwarding the accepted prefix. Its KV truncate length is anchored on `moe_seq_offset`,
    // NOT `cache.step`: layer 0 is linear-attention and never calls `cache.update`, so `cache.step`
    // stays stale (~0) while full-attention KV entries track `moe_seq_offset`.
    const rollback = pldRollbackStrategy(xfm, &self.ctx);
    const kv_step_snap = self.ctx.cache.step;
    var kv_snap: ?transformer_mod.KVCacheSnapshot = if (rollback == .snapshot) try self.ctx.cache.snapshot() else null;
    defer if (kv_snap) |*snap| snap.deinit();
    var ssm_snaps: ?[]SSMCacheEntrySnapshot = null;
    defer if (ssm_snaps) |snaps| {
        for (snaps) |*sn| ssmSnapshotDeinit(sn);
        xfm.allocator.free(snaps);
    };
    // Keep SSM snapshots on `.gdn_truncate` too so any verify arm that skips `spec_state_seq`
    // capture still falls back cleanly to KV truncate + SSM restore + replay.
    if (rollback != .pure_attn_truncate) {
        if (self.ctx.ssm_entries) |entries| {
            const out = try xfm.allocator.alloc(SSMCacheEntrySnapshot, entries.len);
            for (entries, 0..) |*entry, i| out[i] = ssmSnapshot(entry);
            ssm_snaps = out;
        }
    }
    const moe_seq_offset_snap = self.ctx.moe_seq_offset.*;

    // ── Phase 4: Verify forward `[t1, draft[0..m-1]]` length 1+m ──
    // cache.step at start = prompt_len + TE; after = prompt_len + TE + 1 + m.
    //   verify_logits[0]   predicts the slot AFTER t1     → candidate for draft[0]
    //   verify_logits[i]   predicts the slot AFTER draft[i-1] (i = 1..m-1)
    //                                                     → candidate for draft[i]
    //   verify_logits[m]   predicts the slot AFTER draft[m-1]
    //                                                     → "bonus" position (full-accept new_t1)
    const seq_len: c_int = @intCast(1 + m);
    const verify_input_buf = try allocator.alloc(i32, 1 + m);
    defer allocator.free(verify_input_buf);
    verify_input_buf[0] = @intCast(t1);
    for (draft, 0..) |d, i| verify_input_buf[1 + i] = @intCast(d);
    const verify_shape = [_]c_int{ 1, seq_len };
    const verify_input = mlx.mlx_array_new_data(verify_input_buf.ptr, &verify_shape, 2, .int32);
    defer _ = mlx.mlx_array_free(verify_input);

    // Enable per-position SSM capture for the verify pass on a GDN trunk so
    // partial accept can roll back without a re-forward. Self-detecting:
    // only GatedDeltaNet layers actually populate `spec_state_seq`, so
    // pure-attention / Mamba2 / LFM2 fall through to the snapshot fallback.
    self.ctx.capture_ssm_seq = self.ctx.ssm_entries != null;
    // The verify rows are provisional and read every position's logits: mark
    // the forward so a module-owned plugin keeps a rollback point and returns
    // all rows (the re-forward below lands back at this position).
    self.ctx.spec_verify = true;
    defer self.ctx.spec_verify = false;
    var verify_logits = try xfm.forwardWith(&self.ctx, verify_input);
    errdefer _ = mlx.mlx_array_free(verify_logits);
    self.ctx.capture_ssm_seq = false;
    // Always free the transient capture buffers before returning, however
    // we exit this round (full accept, partial accept, or error).
    defer if (self.ctx.ssm_entries) |entries| {
        for (entries) |*entry| transformer_mod.ssmFreeSpecCapture(entry);
    };
    // verify_logits shape [1, 1+m, V]. Sliced and freed below.
    self.pld_attempted += 1;

    const vl_shape = mlx.getShape(verify_logits);
    const slice_strides = [_]c_int{ 1, 1, 1 };

    // ── Phase 5 & 6: Walk drafts + select new_t1 ──
    // Greedy mode evaluates ONE collective `verifyArgmax` over the full `[1, 1+m, V]`
    // block (1 GPU sync instead of up to 1+m per-row syncs) and reuses row `accepted`
    // directly when no penalty or phase-split temperature alters the correction draw.
    // Stochastic mode slices per-position rows for residual/bonus sampling.
    var accepted: u32 = 0;
    var full_accept = false;
    const new_t1: u32 = blk: {
        if (stochastic) {
            const per_pos_logits = try allocator.alloc(mlx.mlx_array, 1 + m);
            var per_pos_logits_n: usize = 0;
            defer {
                for (per_pos_logits[0..per_pos_logits_n]) |arr| _ = mlx.mlx_array_free(arr);
                allocator.free(per_pos_logits);
            }
            for (per_pos_logits, 0..) |*slot, idx| {
                slot.* = mlx.mlx_array_new();
                per_pos_logits_n = idx + 1;
                const start = [_]c_int{ 0, @intCast(idx), 0 };
                const stop = [_]c_int{ vl_shape[0], @as(c_int, @intCast(idx)) + 1, vl_shape[2] };
                try mlx.check(mlx.mlx_slice(slot, verify_logits, &start, 3, &stop, 3, &slice_strides, 3, s));
            }
            _ = mlx.mlx_array_free(verify_logits);
            verify_logits = .{ .ctx = null };

            var i: u32 = 0;
            while (i < m) : (i += 1) {
                const target_p = try probsAtLastPos(per_pos_logits[i], self.sampling, s);
                defer _ = mlx.mlx_array_free(target_p);
                const p_draft = try probAt(target_p, draft[i], s);
                const accept_prob: f32 = @min(1.0, p_draft);
                const u: f32 = self.prng.random().float(f32);
                if (u >= accept_prob) break;
                accepted += 1;
            }
            accepted = capAcceptedForTokenBudget(accepted, self.completion_tokens, self.max_tokens);
            if (self.draftCut(t1, draft[0..accepted])) |cut| {
                accepted = @intCast(cut);
                break :blk draft[cut];
            }
            full_accept = accepted == m;

            const probs = try probsAtLastPos(per_pos_logits[accepted], self.sampling, s);
            defer _ = mlx.mlx_array_free(probs);
            if (!full_accept) {
                const onehot = try pldOneHotRow(draft[accepted], vl_shape[2], s);
                defer _ = mlx.mlx_array_free(onehot);
                break :blk try sampleResidual(probs, onehot, self.correctionDraw(accepted), s);
            }
            break :blk try sampleFromProbs(probs, self.correctionDraw(accepted), s);
        } else {
            var picked = try verifyArgmax(verify_logits, self.sampling.suppress_mask, s);
            defer picked.deinit();
            const need_row_sample = (self.sampling.penalized() and self.generated_ids.items.len > 0) or
                (self.has_pending_token and self.pipelinedPhaseSplit() != null);
            if (!need_row_sample) {
                _ = mlx.mlx_array_free(verify_logits);
                verify_logits = .{ .ctx = null };
            }
            try mlx.check(mlx.mlx_array_eval(picked.lazy()));
            const greedy_ids = try picked.ids(1 + m);
            // Matching stops before the round's cut: the target's own token there is the next pending one.
            const matched = matchGreedyVerifyIds(greedy_ids, draft[0 .. self.draftCut(t1, draft) orelse m], self.completion_tokens, self.max_tokens);
            accepted = matched.accepted;
            full_accept = accepted == m;
            if (!need_row_sample) {
                self.noteSampleDraw();
                break :blk matched.next_token;
            }
            var corr_logits = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(corr_logits);
            const acc_c: c_int = @intCast(accepted);
            try mlx.check(mlx.mlx_slice(&corr_logits, verify_logits, &[_]c_int{ 0, acc_c, 0 }, 3, &[_]c_int{ vl_shape[0], acc_c + 1, vl_shape[2] }, 3, &slice_strides, 3, s));
            _ = mlx.mlx_array_free(verify_logits);
            verify_logits = .{ .ctx = null };
            const lazy = self.sampleLazy(corr_logits);
            defer _ = mlx.mlx_array_free(lazy);
            try mlx.check(mlx.mlx_array_eval(lazy));
            var v: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&v, lazy));
            break :blk @intCast(v);
        }
    };

    // ── Phase 7: Cache rollback on partial accept ──
    // After verify (length 1+m), cache.step = prompt_len + TE + 1 + m.
    // Full accept: TE_new = TE + 1 + m → no rollback.
    // Partial: must land at prompt_len + TE + 1 + accepted = prompt_len + TE_new
    // (TE_new = TE + 1 + accepted). Rollback then re-forward
    // `[t1, draft[0..accepted-1]]` length 1+accepted (with hidden capture
    // not needed here — just the cache advance).
    //
    // The accepted=0 case (= first draft rejected) MUST still re-forward
    // [t1] length 1: in v1 the t1 forward had been done eagerly before
    // verify; v2 includes t1 IN the verify forward, so rollback rolls
    // both t1 AND the drafts. Skipping the re-forward here would leave
    // the cache at prompt_len + TE — one short of the post-emit invariant.
    if (!full_accept) {
        const accepted_len: usize = 1 + @as(usize, accepted);
        const gdn_captured = if (self.ctx.ssm_entries) |entries|
            entries.len > 0 and entries[0].spec_state_seq.ctx != null
        else
            false;

        if (gdn_captured) {
            // `truncate` overwrites cache.step with its length arg; on this
            // family cache.step is a stale counter the model never reads
            // (positioning is moe_seq_offset), so preserve the pre-verify
            // value to keep the prefix cache's kv_step bookkeeping identical
            // to the restore-based fallback.
            try self.ctx.cache.truncate(moe_seq_offset_snap + accepted_len, s);
            self.ctx.cache.step = kv_step_snap;
            try self.rollbackSsmFromCapture(self.ctx.ssm_entries.?, accepted, 1 + m, s);
            self.ctx.moe_seq_offset.* = moe_seq_offset_snap + accepted_len;
        } else {
            if (kv_snap) |*snap| {
                try self.ctx.cache.restore(snap);
            } else if (rollback == .gdn_truncate) {
                // `.gdn_truncate` fallback when a verify arm did not populate `spec_state_seq`.
                try self.ctx.cache.truncate(moe_seq_offset_snap, s);
                self.ctx.cache.step = kv_step_snap;
            } else {
                // `.pure_attn_truncate`: rewind to pre-verify length and re-forward `[t1, accepted]`
                // so K/V matches the narrower matmul width bit-for-bit.
                try self.ctx.cache.truncate(kv_step_snap, s);
            }
            if (ssm_snaps) |snaps| {
                for (self.ctx.ssm_entries.?, snaps) |*entry, *sn| try ssmRestore(entry, sn);
            }
            self.ctx.moe_seq_offset.* = moe_seq_offset_snap;

            const re_seq_len: c_int = @intCast(accepted_len);
            const re_input_buf = try allocator.alloc(i32, accepted_len);
            defer allocator.free(re_input_buf);
            re_input_buf[0] = @intCast(t1);
            for (draft[0..accepted], 0..) |d, i| re_input_buf[1 + i] = @intCast(d);
            const re_shape = [_]c_int{ 1, re_seq_len };
            const re_input = mlx.mlx_array_new_data(re_input_buf.ptr, &re_shape, 2, .int32);
            defer _ = mlx.mlx_array_free(re_input);
            const re_logits = try xfm.forwardWith(&self.ctx, re_input);
            _ = mlx.mlx_array_free(re_logits);
        }
    }

    // ── Phase 8: Commit emitted tokens ──
    // Tokens emitted: [t1, draft[0..accepted]] = 1 + accepted.
    const num_emit: u32 = 1 + accepted;
    const tokens = try allocator.alloc(u32, num_emit);
    tokens[0] = t1;
    for (draft[0..accepted], 0..) |d, i| tokens[1 + i] = d;

    try self.generated_ids.append(allocator, t1);
    for (draft[0..accepted]) |d| try self.generated_ids.append(allocator, d);

    self.pld_accepted_tokens += accepted;
    self.advanceStep(num_emit);

    // No post-step forward — `next_token_id = new_t1` and exit. The next
    // nextPld call sees t1 NOT in cache (new invariant).
    self.next_token_id = new_t1;

    // Yield-gate accounting for verify steps (cold steps update in their
    // own branch above).
    self.yield_steps += 1;
    self.yield_accepted += accepted;

    // Runtime acceptance gate: after warmup, if the per-draft acceptance
    // probability is below the threshold, disable speculation for the rest
    // of this request (the re-enable check can bring it back when the
    // generated tail turns repetitive). PLD's `drafts_per_round` is the
    // upper-bound draft length (`max_draft`); matches with shorter accepts
    // still divide by this max so a workload with consistently-short
    // n-gram matches DOES get throttled.
    if (runtimeGateShouldDisable(self.pld_attempted, self.pld_accepted_tokens, max_draft)) {
        const drafts_proposed: u64 = self.pld_attempted * @as(u64, max_draft);
        const rate: f32 = if (drafts_proposed > 0)
            @as(f32, @floatFromInt(self.pld_accepted_tokens)) /
                @as(f32, @floatFromInt(drafts_proposed))
        else
            0.0;
        log.info(
            "  pld=disabled (runtime per-draft rate {d:.2} < {d:.2} after {d} attempts)\n",
            .{ rate, RUNTIME_GATE_MIN_PER_DRAFT_RATE, self.pld_attempted },
        );
        self.spec_disabled_runtime = true;
        self.disabled_steps = 0;
    }

    if (self.recall) |*rd| {
        if (recall_used) {
            // The copy's landing feeds its band's rate (and a zero-landing
            // copy quiets the stream for a few rounds).
            rd.observe(recall_proposed, @intCast(accepted), self.recall_round);
        } else {
            // The stream's own in-context round landed 1+accepted tokens.
            rd.noteHead(num_emit);
        }
    }

    return PldStepResult{
        .tokens = tokens,
        .accepted_tokens = accepted,
        .used_lookup = true,
        .drafts = .{ .offered = m, .source = .copy },
    };
}

test "pldRollbackStrategy: picks pure_attn_truncate, gdn_truncate, or snapshot across model and context guards" {
    // Bar: only plain non-sliding pure-attention and GDN trunks skip KV snapshots; every stateful guard keeps `.snapshot`.
    const t = std.testing;
    const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;
    var cache = try transformer_mod.KVCache.init(t.allocator, 2);
    defer cache.deinit();
    var offset: usize = 0;
    var cfg = ModelConfig{ .has_sliding_window = false, .sliding_window = 0 };
    var ctx = transformer_mod.ForwardCtx{
        .cache = &cache,
        .moe_seq_offset = &offset,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    try t.expectEqual(PldRollback.pure_attn_truncate, pldRollbackStrategyFor(false, false, &cfg, false, &ctx));
    try t.expectEqual(PldRollback.snapshot, pldRollbackStrategyFor(true, false, &cfg, false, &ctx));
    try t.expectEqual(PldRollback.snapshot, pldRollbackStrategyFor(false, true, &cfg, false, &ctx));

    cfg.has_sliding_window = true;
    cfg.sliding_window = 1024;
    try t.expectEqual(PldRollback.snapshot, pldRollbackStrategyFor(false, false, &cfg, false, &ctx));
    cfg.has_sliding_window = false;
    cfg.sliding_window = 0;

    cache.entries[0].initialized = true;
    cache.entries[0].keep = 4;
    try t.expectEqual(PldRollback.snapshot, pldRollbackStrategyFor(false, false, &cfg, false, &ctx));
    cache.entries[0].keep = 0;
    cache.entries[0].initialized = false;

    var hidden_cap: mlx.mlx_array = .{ .ctx = null };
    ctx.capture_hidden = &hidden_cap;
    try t.expectEqual(PldRollback.snapshot, pldRollbackStrategyFor(false, false, &cfg, false, &ctx));
    ctx.capture_hidden = null;

    const mrope = [_]i32{ 0, 0, 0 };
    ctx.mrope_pos = &mrope;
    try t.expectEqual(PldRollback.snapshot, pldRollbackStrategyFor(false, false, &cfg, false, &ctx));
    ctx.mrope_pos = null;

    var ssm = [_]transformer_mod.SSMCacheEntry{std.mem.zeroInit(transformer_mod.SSMCacheEntry, .{})};
    ctx.ssm_entries = &ssm;
    try t.expectEqual(PldRollback.snapshot, pldRollbackStrategyFor(false, false, &cfg, false, &ctx));

    cfg.linear_num_value_heads = 32;
    cfg.full_attention_interval = 4;
    try t.expectEqual(PldRollback.snapshot, pldRollbackStrategyFor(false, false, &cfg, false, &ctx));
    try t.expectEqual(PldRollback.gdn_truncate, pldRollbackStrategyFor(false, false, &cfg, true, &ctx));
}

test "pld greedy verify stops at a tool-call opener and leaves it pending" {
    const t = std.testing;
    var w: @import("../../../sdk/request/name_window.zig").NameWindow = .{ .opener_id = 7, .nodes = &.{}, .token_bytes = undefined, .mask = &.{} };
    var gen: Generator = undefined;
    gen.sampling = .{};
    const draft = [_]u32{ 3, 7, 11, 2 };
    const ids = [_]i32{ 3, 7, 11, 2, 9 };
    try t.expectEqual(@as(?usize, null), gen.toolOpenerCut(&draft));
    gen.sampling.tool_window = &w;
    const got = matchGreedyVerifyIds(&ids, draft[0 .. gen.toolOpenerCut(&draft) orelse draft.len], 0, 100);
    try t.expectEqual(@as(u32, 1), got.accepted);
    try t.expectEqual(@as(u32, 7), got.next_token);
}

test "nextPld: a round after a forced commit publishes the pending token and never forwards it again" {
    // Bar: a name window's release leaves its last token in the cache; a round that drafts from it feeds it twice.
    const t = std.testing;
    const plugin_cfg = @import("../plugin/config.zig");
    const clock = @import("../../../sdk/testing/clock.zig");
    const io_util = @import("../../../sdk/util/io_util.zig");
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // `forward` is undefined: a round that runs the model here crashes the test.
    const table: plugin_abi.ModelTable = .{
        .name = .of("pld_fake"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = undefined,
        .weights = undefined,
        .spec = null,
    };
    var binding = plugin_cfg.Binding{ .table = &table, .parsed = .{ .caps = .{ .owns_decode_state = true } } };
    var bound: plugin_driver.Bound = .{ .table = &table, .model = undefined };
    var xfm: transformer_mod.Transformer = undefined;
    xfm.s = s;
    xfm.plugin = &bound;
    xfm.config = .{ .plugin = &binding };
    xfm.ssm_entries = null;
    xfm.moe_seq_offset = 0;
    xfm.vision_embeddings = null;

    const eos = [_]u32{2};
    const logits_shape = [_]c_int{ 1, 1, 4 };
    var logits_buf = [_]f32{ 0, 0, 1, 0 };
    var gen: Generator = undefined;
    gen.penalty_counts = .{};
    gen.xfm = &xfm;
    gen.ctx = xfm.defaultCtx();
    gen.done = false;
    gen.pld_enabled = true;
    gen.spec_disabled_runtime = false;
    gen.prompt_ids_owned = &.{};
    gen.recall = null;
    gen.sampling = .{ .temperature = 0 };
    gen.logprobs_n = 0;
    gen.step = 1;
    gen.max_tokens = 10;
    gen.timeout_ns = 0;
    gen.stall = .{};
    var clk = clock.Frozen.init(t.io);
    gen.timer = io_util.Stopwatch.init(clk.io());
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(t.allocator);
    gen.eos_token_ids = &eos;
    gen.consecutive_pad = 0;
    // `commitForcedTokens`'s exit: token 3 is in the cache, unpublished, with its successor's logits pending.
    gen.next_token_id = 3;
    gen.has_pending_token = false;
    gen.has_pending_logits = true;
    gen.pending_logits = mlx.mlx_array_new_data(&logits_buf, &logits_shape, 3, .float32);
    defer if (gen.has_pending_logits) {
        _ = mlx.mlx_array_free(gen.pending_logits);
    };
    gen.forwarded_stop = .{ 0, 0 };
    gen.forwarded_stop_len = 0;

    const r = (try nextPld(&gen, t.allocator, 4, 2)).?;
    defer t.allocator.free(r.tokens);
    try t.expectEqualSlices(u32, &.{3}, r.tokens);
    try t.expectEqual(@as(u32, 2), gen.next_token_id);
    try t.expect(!gen.has_pending_logits and !gen.has_pending_token and !gen.done);
}

test "pld collective greedy verify matches per-row argmax acceptance and correction token" {
    // Bar: collective verifyArgmax over [1, 1+m, V] matches per-row argmax across full, partial, and zero accepts.
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const m: u32 = 4;
    const vocab: c_int = 16;
    const cases = [_]struct { winners: [5]u32, draft: [4]u32, want_acc: u32, want_full: bool, want_next: u32 }{
        .{ .winners = .{ 3, 7, 11, 2, 9 }, .draft = .{ 3, 7, 11, 2 }, .want_acc = 4, .want_full = true, .want_next = 9 },
        .{ .winners = .{ 3, 7, 5, 2, 9 }, .draft = .{ 3, 7, 11, 2 }, .want_acc = 2, .want_full = false, .want_next = 5 },
        .{ .winners = .{ 1, 7, 11, 2, 9 }, .draft = .{ 3, 7, 11, 2 }, .want_acc = 0, .want_full = false, .want_next = 1 },
    };
    for (cases) |tc| {
        var host_logits: [5 * 16]f32 = @splat(-1.0);
        for (tc.winners, 0..) |w, row| host_logits[row * 16 + w] = 10.0;
        const shape = [_]c_int{ 1, 5, vocab };
        const logits = mlx.mlx_array_new_data(&host_logits, &shape, 3, .float32);
        defer _ = mlx.mlx_array_free(logits);

        var picked = try verifyArgmax(logits, null, s);
        defer picked.deinit();
        try mlx.check(mlx.mlx_array_eval(picked.lazy()));
        const got = matchGreedyVerifyIds(try picked.ids(1 + m), &tc.draft, 0, 100);
        try t.expectEqual(tc.want_acc, got.accepted);
        try t.expectEqual(tc.want_full, got.full_accept);
        try t.expectEqual(tc.want_next, got.next_token);

        var row_acc: u32 = 0;
        var row_next: u32 = 0;
        const strides = [_]c_int{ 1, 1, 1 };
        for (0..m + 1) |row| {
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            const r_c: c_int = @intCast(row);
            try mlx.check(mlx.mlx_slice(&sl, logits, &.{ 0, r_c, 0 }, 3, &.{ 1, r_c + 1, vocab }, 3, &strides, 3, s));
            var am = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(am);
            try mlx.check(mlx.mlx_argmax_axis(&am, sl, -1, false, s));
            try mlx.check(mlx.mlx_array_eval(am));
            var v: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&v, am));
            if (row < m and @as(u32, @intCast(v)) == tc.draft[row]) {
                row_acc += 1;
            } else {
                row_next = @intCast(v);
                break;
            }
        }
        try t.expectEqual(row_acc, got.accepted);
        try t.expectEqual(row_next, got.next_token);
    }
}

test "pld truncate rollback matches snapshot restore bit-for-bit on dense and kv-quant caches" {
    // Bar: truncating back to pre-verify length and re-appending accepted K/V matches snapshot+restore bit-for-bit on dense and kv-quant caches.
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const kv_quant = @import("../../../sdk/blocks/attention/kv_quant.zig");
    const cfgs = [_]kv_quant.KVQuantConfig{
        .{ .scheme = .off, .bits = 0, .group_size = 0 },
        .{ .scheme = .affine, .bits = 8, .group_size = 64 },
    };
    const pre_len: c_int = 6;
    const verify_len: c_int = 5;
    const acc_len: c_int = 2;
    const head_dim: c_int = 64;
    var pre_buf: [pre_len * head_dim]f32 = undefined;
    var ver_buf: [verify_len * head_dim]f32 = undefined;
    var acc_buf: [acc_len * head_dim]f32 = undefined;
    for (&pre_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 29)) * 0.05 - 0.7;
    for (&ver_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 7) % 31)) * 0.04 - 0.5;
    for (&acc_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 11) % 23)) * 0.06 - 0.6;

    const k_pre = mlx.mlx_array_new_data(&pre_buf, &.{ 1, 1, pre_len, head_dim }, 4, .float32);
    defer _ = mlx.mlx_array_free(k_pre);
    const k_ver = mlx.mlx_array_new_data(&ver_buf, &.{ 1, 1, verify_len, head_dim }, 4, .float32);
    defer _ = mlx.mlx_array_free(k_ver);
    const k_acc = mlx.mlx_array_new_data(&acc_buf, &.{ 1, 1, acc_len, head_dim }, 4, .float32);
    defer _ = mlx.mlx_array_free(k_acc);

    var k_pre_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_pre_bf16);
    var k_ver_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_ver_bf16);
    var k_acc_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_acc_bf16);
    try mlx.check(mlx.mlx_astype(&k_pre_bf16, k_pre, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&k_ver_bf16, k_ver, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&k_acc_bf16, k_acc, .bfloat16, s));

    for (cfgs) |qcfg| {
        var ref_cache = try transformer_mod.KVCache.initWithConfig(t.allocator, 1, qcfg);
        defer ref_cache.deinit();
        var trunc_cache = try transformer_mod.KVCache.initWithConfig(t.allocator, 1, qcfg);
        defer trunc_cache.deinit();

        var p1 = try ref_cache.update(0, k_pre_bf16, k_pre_bf16, s, 32);
        p1.deinit();
        var p2 = try trunc_cache.update(0, k_pre_bf16, k_pre_bf16, s, 32);
        p2.deinit();

        var snap = try ref_cache.snapshot();
        defer snap.deinit();

        var v1 = try ref_cache.update(0, k_ver_bf16, k_ver_bf16, s, 32);
        v1.deinit();
        var v2 = try trunc_cache.update(0, k_ver_bf16, k_ver_bf16, s, 32);
        v2.deinit();

        try ref_cache.restore(&snap);
        try trunc_cache.truncate(@intCast(pre_len), s);
        try t.expectEqual(ref_cache.step, trunc_cache.step);
        try t.expectEqual(ref_cache.entries[0].offset, trunc_cache.entries[0].offset);

        var a1 = try ref_cache.update(0, k_acc_bf16, k_acc_bf16, s, 32);
        defer a1.deinit();
        var a2 = try trunc_cache.update(0, k_acc_bf16, k_acc_bf16, s, 32);
        defer a2.deinit();

        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        var all_eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(all_eq);
        try mlx.check(mlx.mlx_array_equal(&eq, a1.k, a2.k, false, s));
        try mlx.check(mlx.mlx_all(&all_eq, eq, false, s));
        try mlx.check(mlx.mlx_array_eval(all_eq));
        var ok: bool = false;
        try mlx.check(mlx.mlx_array_item_bool(&ok, all_eq));
        try t.expect(ok);
    }

    // Missing-capture `.gdn_truncate` fallback preserves `cache.step`, KV offset, and SSM state.
    var gdn_cache = try transformer_mod.KVCache.initWithConfig(t.allocator, 1, .{ .scheme = .off, .bits = 0, .group_size = 0 });
    defer gdn_cache.deinit();
    var gp = try gdn_cache.update(0, k_pre_bf16, k_pre_bf16, s, 32);
    gp.deinit();
    gdn_cache.step = 0; // stale step on GDN trunks where layer 0 is linear-attention
    var ssm_entry = std.mem.zeroInit(transformer_mod.SSMCacheEntry, .{});
    defer {
        _ = mlx.mlx_array_free(ssm_entry.ssm_state);
        _ = mlx.mlx_array_free(ssm_entry.conv_state);
    }
    var ssm_pre = [_]f32{ 1.25, -2.5, 3.75, 4.0 };
    var ssm_mut = [_]f32{ 9.0, 9.0, 9.0, 9.0 };
    ssm_entry.ssm_state = mlx.mlx_array_new_data(&ssm_pre, &.{ 1, 4 }, 2, .float32);
    ssm_entry.conv_state = mlx.mlx_array_new_data(&ssm_pre, &.{ 1, 4 }, 2, .float32);
    ssm_entry.initialized = true;
    var ssm_snap = ssmSnapshot(&ssm_entry);
    defer ssmSnapshotDeinit(&ssm_snap);

    var gv = try gdn_cache.update(0, k_ver_bf16, k_ver_bf16, s, 32);
    gv.deinit();
    _ = mlx.mlx_array_free(ssm_entry.ssm_state);
    ssm_entry.ssm_state = mlx.mlx_array_new_data(&ssm_mut, &.{ 1, 4 }, 2, .float32);

    try gdn_cache.truncate(@intCast(pre_len), s);
    gdn_cache.step = 0;
    try ssmRestore(&ssm_entry, &ssm_snap);
    try t.expectEqual(@as(usize, 0), gdn_cache.step);
    try t.expectEqual(@as(usize, pre_len), gdn_cache.entries[0].offset);
    var ssm_eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssm_eq);
    var ssm_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssm_all);
    const want_ssm = mlx.mlx_array_new_data(&ssm_pre, &.{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(want_ssm);
    try mlx.check(mlx.mlx_array_equal(&ssm_eq, ssm_entry.ssm_state, want_ssm, false, s));
    try mlx.check(mlx.mlx_all(&ssm_all, ssm_eq, false, s));
    try mlx.check(mlx.mlx_array_eval(ssm_all));
    var ssm_ok: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&ssm_ok, ssm_all));
    try t.expect(ssm_ok);
}

// Bar: under a split thinking temperature a round keeps nothing past the thinking closer: it stays pending, so what
// follows it is sampled at the answer temperature.
test "pld: a round stops at the thinking closer under a split thinking temperature" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const t = std.testing;
    const a = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    const model_mod = @import("../../../sdk/config/model.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    try @import("dflash/dflash.zig").TinyFix.writeTrunk(io, tmp.dir, path, s);
    var config = try model_mod.parseConfig(io, a, path);
    defer config.deinit(a);
    var tok: @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28 };

    var greedy: [6]u32 = undefined;
    {
        var xfm = try plugin_driver.load(io, a, &config, path, mlx.gpuStream()); // the transformer frees its stream
        defer xfm.deinit();
        var gen = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, greedy.len, .{ .temperature = 0.0 }, &.{}, .{ .skip_lazy_preforward = true });
        defer gen.deinit(a);
        for (&greedy) |*id| id.* = (try gen.next(a)) orelse return error.TestUnexpectedStop;
    }

    var xfm = try plugin_driver.load(io, a, &config, path, mlx.gpuStream());
    defer xfm.deinit();
    const closer = greedy[1];
    var bound: @import("../../../sdk/request/forced.zig").ThinkBound = .{ .budget = std.math.maxInt(u32), .opener_id = null, .closer_id = closer, .forced = &.{}, .in_think = true };
    // The thought decodes greedily and the lookup holds its continuation, so the round drafts exactly that.
    var gen = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, 16, .{ .temperature = 0.9, .thinking_temperature = 0.0, .think_bound = &bound, .seed = 1 }, &.{}, .{
        .pld_enabled = true,
        .lookup_prompt = &greedy,
        .skip_lazy_preforward = true,
    });
    defer gen.deinit(a);
    const res = (try gen.nextPld(a, 4, 1)) orelse return error.TestUnexpectedStop;
    defer a.free(res.tokens);
    try t.expectEqual(@as(u64, 1), gen.pld_attempted);
    try t.expectEqualSlices(u32, greedy[0..1], res.tokens);
    try t.expectEqual(closer, gen.next_token_id);
}
