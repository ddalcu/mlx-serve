//! Prefix-cache commit of a finished or cancelled slot, and the decode-end checkpoint.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const transformer_mod = @import("transformer.zig");
const generate_mod = @import("generate.zig");
const HostPrefix = @import("plugin/host_prefix.zig");
const prefix_cache_mod = @import("cache/prefix_cache.zig");
const plugin_driver = @import("plugin/driver.zig");
const plugin_settle = @import("plugin/settle.zig");
const tensor_prefix = @import("cluster/tensor_prefix.zig");
const plugin_abi = @import("../../abi/plugin.zig");
const log = @import("../../sdk/util/log.zig");
const Generator = generate_mod.Generator;
const MtpCacheRef = @import("spec/mtp_head_ref.zig").MtpCacheRef;
const testing = std.testing;

const publishHotCacheResidency = @import("cache/budget.zig").publishHotCacheResidency;
const Scheduler = @import("scheduler.zig").Scheduler;
const Slot = @import("slot.zig").Slot;

fn dflashContextCoversPrefix(context_len: usize, prefix_len: usize) bool {
    return context_len == prefix_len;
}

/// Only an all-pad generation poisons the prefix; a zero-token one still holds a real prefill.
fn commitDeclinesPadOnly(n_gen: usize, all_pad: bool) bool {
    return n_gen > 0 and all_pad;
}

/// PURE: settle the deferred MTP history stash at commit only when it reaches the
/// committed end (or one row short with `last_hidden`), so decode-end restore adopts it.
fn mtpStashSettleWanted(
    base_pos: usize,
    off0: usize,
    n: usize,
    total_len: usize,
    has_mtp: bool,
    has_last_hidden: bool,
) bool {
    if (!has_mtp or n == 0) return false;
    const after_off = std.math.add(usize, base_pos, off0) catch return false;
    const settled = std.math.add(usize, after_off, n) catch return false;
    if (settled == total_len) return true;
    if (!has_last_hidden) return false;
    const with_tail = std.math.add(usize, settled, 1) catch return false;
    return with_tail == total_len;
}

/// Materialize arrays written by `mtpApplyStash` so the cached snapshot does not pin
/// the previous verify round's lazy graph.
fn evalMtpCacheForCommit(mc: *MtpCacheRef) !void {
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    mc.appendEvalArrays(eval_vec);
    if (mc.head()) |t| {
        if (t.qwen4_mtp) |*hm| {
            if (hm.entry.aux_state.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, hm.entry.aux_state);
            if (hm.entry.qsa_pooled.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, hm.entry.qsa_pooled);
        }
    }
    if (mlx.mlx_vector_array_size(eval_vec) > 0) try mlx.check(mlx.mlx_eval(eval_vec));
}

/// Snapshot the live SSM state at the committed length so the next turn resumes after this
/// one's generated tail; prefill snapshots end SSM_SNAPSHOT_BACKOFF tokens before the prompt end.
/// Exact there because every speculative round rolls the GDN state back before it returns.
fn appendDecodeEndCheckpoint(
    slot: *Slot,
    gen: *Generator,
    cps: []transformer_mod.SSMCheckpoint,
    total_len: usize,
) []transformer_mod.SSMCheckpoint {
    const entries = slot.ssm_entries orelse return cps;
    const xfm = slot.model.transformer orelse return cps;
    const a = gen.ssm_checkpoint_alloc orelse return cps;
    const newest: ?usize = if (cps.len > 0) cps[cps.len - 1].pos else null;
    // A plain pipelined step that met its stop already forwarded the stop token and a lookahead.
    if (slot.moe_seq_offset > total_len) _ = gen.rollbackSsmTo(total_len);
    if (!decodeEndCheckpointWanted(slot.full_prompt.len, total_len, slot.moe_seq_offset, newest)) {
        if (slot.moe_seq_offset != total_len) log.debug("[hot-cache] decode-end checkpoint skipped: live position {d}, committed {d}\n", .{ slot.moe_seq_offset, total_len });
        return cps;
    }
    var cp = transformer_mod.captureSsmCheckpoint(a, entries, total_len, xfm.s) catch |err| {
        log.warn("[hot-cache] decode-end checkpoint failed: {s} — the next turn re-forwards this tail\n", .{@errorName(err)});
        return cps;
    };
    const out = a.realloc(cps, cps.len + 1) catch {
        cp.deinit(a);
        return cps;
    };
    out[out.len - 1] = cp;
    logDecodeEndCheckpoint(total_len, slot.full_prompt.len);
    return out;
}

fn logDecodeEndCheckpoint(total_len: usize, prompt_len: usize) void {
    log.info("  [hot-cache] decode-end checkpoint at {d} ({d} prompt + {d} generated)\n", .{ total_len, prompt_len, total_len -| prompt_len });
}

/// PURE: the live state must describe exactly the committed tokens, past every prefill snapshot.
/// `live_pos` counts tokens on media slots too: the M-RoPE shift is `mrope_delta`, kept apart.
fn decodeEndCheckpointWanted(prompt_len: usize, total_len: usize, live_pos: usize, newest_cp: ?usize) bool {
    if (total_len <= prompt_len or live_pos != total_len) return false;
    if (newest_cp) |pos| return pos < total_len;
    return true;
}

/// The tokens a finished slot's state holds: its prompt, what it generated and forwarded, then `stop` (the stop
/// token and lookahead a plain pipelined step forwarded before it saw the stop), with `spare` zeros after them.
/// Caller frees.
fn heldTokens(a: std.mem.Allocator, prompt: []const u32, forwarded: []const u32, stop: []const u32, spare: usize) ![]u32 {
    const out = try a.alloc(u32, prompt.len + forwarded.len + stop.len + spare);
    @memcpy(out[0..prompt.len], prompt);
    @memcpy(out[prompt.len..][0..forwarded.len], forwarded);
    @memcpy(out[prompt.len + forwarded.len ..][0..stop.len], stop);
    @memset(out[prompt.len + forwarded.len + stop.len ..], 0);
    return out;
}

/// A module-owned slot's state where decode stopped, committed beside its prompt boundary so the next turn resumes
/// after the generated tail. A plugin captures at a prompt's last token: the slot is handed its own tokens and one
/// more as a prompt it already stands at the end of, and refuses when it stands elsewhere.
fn commitModuleDecodeEnd(sch: *Scheduler, slot: *Slot, gen: *Generator, binding: prefix_cache_mod.ModuleBinding, hc: *prefix_cache_mod.HotPrefixCache, boundary_seq: u64) void {
    const forwarded = gen.generated_ids.items[0 .. gen.generated_ids.items.len - gen.unforwarded_tail];
    if (forwarded.len == 0) return;
    // A plain pipelined step leaves its stop and lookahead forwarded; a draft round leaves neither.
    const stops = [_][]const u32{ gen.forwarded_stop[0..gen.forwarded_stop_len], &.{} };
    for (stops[if (gen.forwarded_stop_len > 0) 0 else 1..]) |stop| {
        const held = heldTokens(sch.allocator, slot.full_prompt, forwarded, stop, 1) catch return;
        defer sch.allocator.free(held);
        const ids = held[0 .. held.len - 1];
        const had_error = mlx.errorPending();
        if (!plugin_driver.auxBeginPrompt(binding.xfm, gen.ctx.plugin_slot, held, slot.vision_embeddings, ids.len, true).isOk()) {
            mlx.dropLatchedErrorUnless(had_error);
            continue;
        }
        const snap = plugin_driver.auxSnapshot(binding.xfm, gen.ctx.plugin_slot) orelse return;
        var info: plugin_abi.AuxSnapshotInfo = .{};
        if (!plugin_driver.auxDescribe(binding.xfm, snap, &info).isOk() or !std.mem.eql(u32, info.ids.slice(), ids) or mlx.errorPending()) {
            plugin_driver.auxFree(binding.xfm, snap);
            return;
        }
        const st = hc.commitModuleTail(binding, snap, info.ids.slice(), info.prefix_key, slot.media, slot.has_tools, slot.cache.config, slot.cache_key, slot.session, slot.full_prompt.len, boundary_seq) catch |err| {
            log.warn("[hot-cache] module decode-end commit failed: {s}\n", .{@errorName(err)});
            return;
        };
        if (st == .ok) logDecodeEndCheckpoint(ids.len, slot.full_prompt.len);
        return;
    }
    log.debug("[hot-cache] decode-end checkpoint skipped: the module stands past {d} prompt + {d} generated\n", .{ slot.full_prompt.len, forwarded.len });
}

/// Where a tensor group's host keeps the caches, has every rank save `slot`'s answer with its prompt, so the next turn
/// reads only what follows it. The tokens then saved, which the caller frees; null where the prompt is saved alone.
fn extendToAnswer(sch: *Scheduler, slot: *const Slot, gen: *Generator, binding: prefix_cache_mod.ModuleBinding) ?[]u32 {
    const peer = binding.peer orelse return null;
    const plugin = binding.xfm.plugin orelse return null;
    const host = plugin.host_prefix orelse return null;
    // No way back to the answer's end for a recurrent state that ran past it.
    if (gen.generated_ids.items.len <= gen.unforwarded_tail or (if (slot.ctx.ssm_entries) |states| states.len > 0 else false)) return null;
    const forwarded = gen.generated_ids.items[0 .. gen.generated_ids.items.len - gen.unforwarded_tail];
    const held = heldTokens(sch.allocator, slot.full_prompt, forwarded, &.{}, 0) catch return null;
    const at = plugin_driver.positionOf(plugin, &gen.ctx);
    // A plain pipelined step has read a token it has not published, and at a stop one more; `extend` cuts both.
    const known = at >= held.len and at <= held.len + 2;
    if (known and (tensor_prefix.extend(peer, gen.ctx.plugin_slot, held, forwarded.len) catch false) and host.extend(gen.ctx.plugin_slot, held)) return held;
    log.info("  [hot-cache] the answer is not saved with its prompt: the model stands at {d}, not {d} prompt + {d} generated\n", .{ at, slot.full_prompt.len, forwarded.len });
    sch.allocator.free(held);
    return null;
}

/// A cancelled module slot's prompt, as far as it got: its completed boundary when decode had begun, else the last
/// prefill chunk the plugin forwarded (`AuxHooks.snapshot`). The same prompt then resumes there instead of
/// prefilling from zero. Nothing is kept under the commit floor, as for a cancelled KV prefill, nor when the slot
/// forwarded nothing past the entry it restored.
fn commitCancelledModule(sch: *Scheduler, slot: *Slot, xfm: *transformer_mod.Transformer, binding: prefix_cache_mod.ModuleBinding, hc: *prefix_cache_mod.HotPrefixCache) void {
    const id = if (slot.legacy_gen) |*g| blk: {
        if (commitDeclinesPadOnly(g.generated_ids.items.len, slot.was_pad_only)) return;
        break :blk g.ctx.plugin_slot;
    } else plugin_settle.slotId(xfm.plugin orelse return, &slot.ctx);
    const snap = plugin_driver.auxSnapshot(xfm, id) orelse return;
    var info: plugin_abi.AuxSnapshotInfo = .{};
    if (!plugin_driver.auxDescribe(xfm, snap, &info).isOk() or
        info.n < prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS or info.n <= slot.cached_tokens or info.n != info.ids.len or info.n > slot.full_prompt.len or
        !std.mem.eql(u32, info.ids.slice(), slot.full_prompt[0..@intCast(info.n)]) or mlx.errorPending())
    {
        plugin_driver.auxFree(xfm, snap);
        return;
    }
    const n: usize = @intCast(info.n);
    const st = hc.commitModule(binding, snap, info.ids.slice(), info.prefix_key, slot.media, slot.has_tools, slot.cache.config, slot.cache_key, slot.session) catch |err| {
        log.warn("[hot-cache] cancelled module commit failed: {s}\n", .{@errorName(err)});
        return;
    };
    if (st == .ok) log.info("[hot-cache] committed {d}/{d} prompt tokens from a cancelled request\n", .{ n, slot.full_prompt.len });
    publishHotCacheResidency(sch);
}

/// A module slot's captured prompt boundary, committed: what the snapshot describes, without anything generated after
/// it. Null when the slot holds none; a zero entry when the cache declined it.
pub fn commitModuleBoundary(slot: *Slot, prompt: []const u32, id: u32, binding: prefix_cache_mod.ModuleBinding, hc: *prefix_cache_mod.HotPrefixCache) ?prefix_cache_mod.ModuleBoundary {
    const xfm = binding.xfm;
    const snap = plugin_driver.auxSnapshot(xfm, id) orelse return null;
    var info: plugin_abi.AuxSnapshotInfo = .{};
    if (!plugin_driver.auxDescribe(xfm, snap, &info).isOk() or
        (binding.peer != null and xfm.plugin.?.host_prefix == null and info.n != prompt.len - 1) or
        info.n == 0 or info.n != info.ids.len or info.n > prompt.len or
        !std.mem.eql(u32, info.ids.slice(), prompt[0..@intCast(info.n)]) or mlx.errorPending())
    {
        plugin_driver.auxFree(xfm, snap);
        return null;
    }
    var from = binding;
    from.slot = id;
    const outer = hc.saver;
    hc.saver = @intFromPtr(slot);
    defer hc.saver = outer;
    const st = hc.commitModule(from, snap, info.ids.slice(), info.prefix_key, slot.media, slot.has_tools, slot.cache.config, slot.cache_key, slot.session) catch |err| {
        log.warn("[hot-cache] module commit failed: {s}\n", .{@errorName(err)});
        return null;
    };
    return if (st == .ok) .{ .seq = st.ok.seq, .entry_id = st.ok.entry_id, .disk_id = st.ok.disk_id } else .{};
}

/// The requests looked at: the next to run. All of a long line would compare gigabytes of tokens under `queue_mu`.
const AWAITED_MAX = 8;

/// Marks the entries of `slot`'s cache that the next requests in line go on from, before `slot` makes room there. A
/// mark stands until the next look. Images are not looked at: their entries are not matched by token alone.
pub fn noteAwaited(sch: *Scheduler, slot: *const Slot) void {
    lookAhead(sch, slot.prefix_cache orelse return, slot);
}

/// `noteAwaited` in any model's cache `hc`. With no prompt asking for room, what they go on from stays instead.
pub fn lookAhead(sch: *Scheduler, hc: *prefix_cache_mod.HotPrefixCache, asks: ?*const Slot) void {
    if (asks != null) hc.clearAwaited();
    var place: u32 = 0;
    var looked: u32 = 0;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for ([_][]const *Slot{ sch.prefilling[sch.prefilling_from..sch.n_prefilling], sch.pending.items }) |line| for (line) |s| {
        place += 1;
        if (s == asks or s.prefix_cache != hc or (asks != null and (s.media.len > 0 or s.vision_embeddings != null))) continue;
        const lookup = s.cacheLookup() orelse continue;
        if (looked == AWAITED_MAX) return;
        looked += 1;
        if (asks != null) hc.awaitEntry(lookup, place) else hc.markWaiting(lookup);
    };
}

/// The prompt boundary goes to the cache as soon as the prompt is read: a request with the same prompt that waits
/// behind this one restores it instead of reading it again. `commitSlotIfApplicable` adds the decode end.
pub fn commitPromptBoundary(sch: *Scheduler, slot: *Slot) void {
    const hc = slot.prefix_cache orelse return;
    const gen = if (slot.legacy_gen) |*g| g else return;
    const binding = prefix_cache_mod.ModuleBinding.forVariant(slot.model.transformer orelse return, slot.cache_variant) orelse return;
    if (slot.error_code != null or mlx.errorPending()) return;
    if (binding.peer != null and !slot.tensorPrefixEligible()) return;
    // The host's snapshot shares the live KV, so the next append copies it on every rank. Without room for both here,
    // or with a prompt so long that another rank may not have it, the prompt is kept when its answer ends.
    if (binding.xfm.plugin.?.host_prefix != null) if (@import("scheduler.zig").prefill_admission_fits) |fits| if (slot.model.config) |cfg| {
        if (slot.full_prompt.len *| cfg.kvBytesPerToken() >= HostPrefix.MOVE_BYTES or
            !fits(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, 0, 0, false, slot.enable_mtp)) return;
    };
    noteAwaited(sch, slot);
    slot.module_boundary = commitModuleBoundary(slot, slot.full_prompt, gen.ctx.plugin_slot, binding, hc);
    if (slot.module_boundary) |b| {
        hc.holdModuleBoundary(b, true);
        publishHotCacheResidency(sch);
    }
}

/// Whether a finished slot is eligible to commit to the hot prefix cache.
/// Shared by `commitSlotIfApplicable` and `batching/tick.zig`'s same-tick commit selection so both agree.
pub fn commitSlotEligible(slot: *const Slot) bool {
    if (slot.prefix_cache == null or slot.error_code != null) return false;
    if (slot.legacy_gen) |*g| {
        if (commitDeclinesPadOnly(g.generated_ids.items.len, slot.was_pad_only)) return false;
    }
    return true;
}

/// What an ended slot leaves in the cache: its commit when `commit`. An all-pad answer says the prompt's state is
/// bad, so what was committed while the prompt was read goes again, whether the slot commits, was not picked to or failed.
pub fn settleSlotCache(sch: *Scheduler, slot: *Slot, commit: bool) void {
    if (slot.legacy_gen) |*g| for ([_]?prefix_cache_mod.ModuleBoundary{ slot.module_start, slot.module_boundary }) |saved| {
        const b = saved orelse continue;
        if (commitDeclinesPadOnly(g.generated_ids.items.len, slot.was_pad_only))
            slot.prefix_cache.?.dropModuleBoundary(b, "its answer was all padding")
        else
            slot.prefix_cache.?.holdModuleBoundary(b, false);
    };
    if (commit) commitSlotIfApplicable(sch, slot);
}

/// Phase A6: commit a successfully completed slot's KV cache to the hot
/// prefix cache. Called from the inference thread BEFORE `markFinished`
/// broadcasts, so the slot is still alive (the conn thread is blocked in
/// `waitNext`). Skipped for pad-only generations, vision-bearing slots
/// (stale embeddings would be reused), and slots with no generated tokens.
pub fn commitSlotIfApplicable(sch: *Scheduler, slot: *Slot) void {
    // Phase D: per-model prefix cache — read off the slot's LoadedModel.
    if (!commitSlotEligible(slot)) return;
    const hc: *prefix_cache_mod.HotPrefixCache = slot.prefix_cache.?;
    // `finishSlot` can be reached on an EOS the failing forward itself produced, before the
    // tick wrapper reads the latch: an unread latch means the KV under this commit may be garbage.
    if (mlx.errorPending()) return;
    hc.saver = @intFromPtr(slot);
    defer hc.saver = null;
    noteAwaited(sch, slot);
    if (slot.model.transformer) |xfm| if (prefix_cache_mod.ModuleBinding.forVariant(xfm, slot.cache_variant)) |binding| {
        if (slot.cancelled.load(.acquire)) {
            if (binding.peer == null) commitCancelledModule(sch, slot, xfm, binding, hc);
            // Every rank read a tensor group's prompt whole before its answer began.
            if (binding.peer == null or xfm.plugin.?.host_prefix == null) return;
        }
        if (binding.peer != null and !slot.tensorPrefixEligible()) return;
        const gen = if (slot.legacy_gen) |*g| g else return;
        if (commitDeclinesPadOnly(gen.generated_ids.items.len, slot.was_pad_only)) return;
        if (extendToAnswer(sch, slot, gen, binding)) |held| {
            defer sch.allocator.free(held);
            if (commitModuleBoundary(slot, held, gen.ctx.plugin_slot, binding, hc)) |whole| if (whole.entry_id != 0) {
                logDecodeEndCheckpoint(held.len, slot.full_prompt.len);
                if (slot.module_boundary) |b| hc.dropCoveredBoundary(b, whole.entry_id);
                publishHotCacheResidency(sch);
                return;
            };
            if (mlx.errorPending()) return;
        }
        // The prompt alone, also where some rank did not take its answer.
        if (binding.xfm.plugin) |b| if (b.host_prefix) |h| h.settle(gen.ctx.plugin_slot, 0);
        const boundary = slot.module_boundary orelse commitModuleBoundary(slot, slot.full_prompt, gen.ctx.plugin_slot, binding, hc) orelse return;
        if (binding.peer == null) commitModuleDecodeEnd(sch, slot, gen, binding, hc, boundary.seq);
        publishHotCacheResidency(sch);
        if (binding.peer == null and boundary.entry_id != 0) {
            if (sch.valkey_tier) |vt| {
                for (hc.entries.items) |*e| {
                    if (e.id == boundary.entry_id) {
                        const n = @min(if (e.module) |m| m.n else e.tokens.len, slot.full_prompt.len);
                        vt.onSlotCommitted(sch, slot, slot.full_prompt[0..n]);
                        break;
                    }
                }
            }
        }
        return;
    };
    const gen_ptr = if (slot.legacy_gen) |*g| g else {
        // A Generator-less slot whose cache is non-empty is a prefill the
        // client disconnected from mid-chunk-loop: initWithOptions threw
        // error.Cancelled before `slot.legacy_gen = gen` ever ran, but every
        // chunk that DID forward still lives in slot.cache. Commit that
        // forwarded prefix instead of dropping it. This arm sits ABOVE the
        // pad-only guard: `was_pad_only` starts true and only flips on the
        // first pushed token, so a slot that never pushed one is not
        // pad-POISONED, it is merely empty.
        commitCancelledPrefillSlot(slot, hc);
        publishHotCacheResidency(sch);
        return;
    };
    const n_gen = gen_ptr.generated_ids.items.len;
    if (commitDeclinesPadOnly(n_gen, slot.was_pad_only)) return;

    // Construct the full token sequence: the original prompt + everything
    // generated this turn that the cache holds — Generator forwarded each
    // emitted token into slot.cache as it was sampled, except an
    // `unforwarded_tail` the key must not claim.
    const forwarded = gen_ptr.generated_ids.items[0 .. gen_ptr.generated_ids.items.len - gen_ptr.unforwarded_tail];
    const gen_len = slot.full_prompt.len + forwarded.len;
    const stop_tail = gen_ptr.forwarded_stop[0..if (slot.moe_seq_offset == gen_len + gen_ptr.forwarded_stop_len) gen_ptr.forwarded_stop_len else 0];
    const total_tokens = heldTokens(sch.allocator, slot.full_prompt, forwarded, stop_tail, 0) catch return;
    defer sch.allocator.free(total_tokens);
    const total_len = total_tokens.len;

    // Phase 1: drain any SSM checkpoints captured by the Generator's prefill
    // loop and hand them to the cache alongside the KV snapshot. For plain-
    // attn models this returns an empty slice (no allocator hit). Ownership
    // transfers to the cache via `commitWithSsm`; freeing happens on
    // eviction.
    const ssm_cps_slice = appendDecodeEndCheckpoint(slot, gen_ptr, gen_ptr.takeSsmCheckpoints(), total_len);
    const ssm_cps_opt: ?[]transformer_mod.SSMCheckpoint = if (ssm_cps_slice.len > 0) ssm_cps_slice else null;
    if (ssm_cps_slice.len == 0 and gen_ptr.ssm_checkpoint_alloc != null) {
        // Empty list — free the (zero-length) slice we got back so the
        // allocator's bookkeeping stays clean.
        gen_ptr.ssm_checkpoint_alloc.?.free(ssm_cps_slice);
    }
    // qwen4_exp: the newest checkpoint takes the slot's live QSA indexer history as a view
    // of the capacity buffer (the slot is torn down right after). A failure commits the
    // entry history-less, which a QSA arch treats as a miss.
    if (ssm_cps_opt) |cps| {
        if (transformer_mod.qsaHistoryShareEnabled() and !transformer_mod.checkpointHasQsaPooled(&cps[cps.len - 1])) {
            if (slot.ssm_entries) |ents| {
                if (slot.model.transformer) |xf| {
                    transformer_mod.handoffQsaHistoryToLatest(cps, ents, xf.s) catch |err| {
                        log.warn("[hot-cache] QSA history handoff failed: {s} — committing without it\n", .{@errorName(err)});
                    };
                }
            }
        }
    }
    // Plain DFlash rounds park their captures; they join the context before it is paired with the prefix.
    gen_ptr.dflashSettle(slot.allocator, total_len) catch |err| log.warn("[hot-cache] dflash context settle failed: {s} — not committed\n", .{@errorName(err)});
    // A runtime fallback leaves the dormant assistant context at its last
    // speculative boundary while serial decode continues growing the trunk.
    // Only pair the assistant payload with this prefix when both end at the
    // exact same absolute position; otherwise the next turn must rebuild it.
    const dflash_commit: ?prefix_cache_mod.DflashCommit = if (gen_ptr.dflash_ctx) |*dc|
        if (dflashContextCoversPrefix(dc.absLen(), total_len))
            .{ .cache = &dc.cache, .base_pos = dc.base_pos }
        else
            null
    else
        null;
    // MTP committed history: settle any pending last-round stash that reaches `total_len`
    // (or one row short with `last_hidden`), truncate off any speculative draft tail, and
    // pair `last_hidden` so the next turn's decode-end restore adopts the head history.
    var mtp_tail: mlx.mlx_array = .{ .ctx = null };
    defer if (mtp_tail.ctx != null) {
        _ = mlx.mlx_array_free(mtp_tail);
    };
    const mtp_commit: ?prefix_cache_mod.DflashCommit = blk: {
        const mc = if (gen_ptr.mtp_cache) |*m| m else break :blk null;
        // A released module head is another slot's to read now; the history stopped
        // growing at the switch anyway.
        if (gen_ptr.mtpModuleHeadReleased()) break :blk null;
        // Any failure in this optional commit block drops the MTP sidecar only; never leak a latched MLX error.
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        if (gen_ptr.mtp_hist_stash) |st| {
            if (mtpStashSettleWanted(gen_ptr.mtp_position_base, st.off0, st.n, total_len, gen_ptr.mtp != null, gen_ptr.has_last_hidden)) {
                gen_ptr.mtpApplyStash() catch |err| {
                    log.warn("[hot-cache] mtp stash settle failed: {s} — not committed\n", .{@errorName(err)});
                    break :blk null;
                };
                if (mlx.errorPending()) break :blk null;
                evalMtpCacheForCommit(mc) catch |err| {
                    log.warn("[hot-cache] mtp stash eval failed: {s} — not committed\n", .{@errorName(err)});
                    break :blk null;
                };
                if (mlx.errorPending()) break :blk null;
            }
        }
        const committed = gen_ptr.mtpCommittedHistoryLen();
        if (committed == 0) break :blk null;
        if (gen_ptr.has_last_hidden and gen_ptr.mtp_position_base + committed + 1 == total_len) {
            mtp_tail = transformer_mod.materializedOwnedCopy(slot.model.transformer.?.s, gen_ptr.last_hidden) catch .{ .ctx = null };
        }
        mc.truncate(committed, slot.model.transformer.?.s) catch |err| {
            log.warn("[hot-cache] mtp history trim failed: {s} — not committed\n", .{@errorName(err)});
            break :blk null;
        };
        // The qwen4_exp in-checkpoint head also commits its QSA half.
        mc.activate();
        const head = mc.head();
        // Its row count IS its cache's step (`KVCache.update` never advances a non-zero
        // layer index); a snapshot whose step disagrees is refused, and says why.
        if (head) |t| {
            const hm = &t.qwen4_mtp.?;
            if (hm.cache.step != hm.seq_offset) {
                log.warn("[hot-cache] mtp head step gap (cache.step={d}, history={d} rows) — head history not committed\n", .{ hm.cache.step, hm.seq_offset });
                break :blk null;
            }
        }
        break :blk .{
            .cache = mc.kv() orelse break :blk null,
            .base_pos = gen_ptr.mtp_position_base,
            .head = if (head) |t| &t.qwen4_mtp.?.entry else null,
            .head_pos_base = if (head) |t| t.qwen4_mtp.?.pos_base else 0,
            .head_marks = if (head) |t| t.qwen4MtpMarks() else &.{},
            .tail_hidden = if (mtp_tail.ctx != null) mtp_tail else null,
        };
    };
    const finish_st = hc.commitWithMediaState(&slot.cache, total_tokens, slot.has_tools, slot.media, slot.cache_key, ssm_cps_opt, dflash_commit, mtp_commit, slot.full_prompt.len, gen_ptr.takeRingTail()) catch |err| {
        // Ownership of the checkpoints transferred to the cache regardless of
        // the outcome — its error paths free them (#330 adjacent: freeing
        // here too was a double free, with a different allocator).
        log.warn("[hot-cache] commit failed: {s}\n", .{@errorName(err)});
        return;
    };
    hc.tagSession(total_tokens, slot.session);
    publishHotCacheResidency(sch);
    switch (finish_st) {
        .ok => |kept| if (sch.valkey_tier) |vt| {
            vt.onSlotCommitted(sch, slot, total_tokens[0..@min(kept, total_tokens.len)]);
        },
        else => {},
    }
}

/// Logical committed length for a cancelled-prefill commit: the tokens
/// actually forwarded into the KV when the chunk loop aborted, clamped to
/// the prompt and gated on the floor below which an entry is LRU pollution
/// rather than saved work. Pure so the policy is unit-testable without a slot.
fn cancelledPrefillCommitLen(step: usize, prompt_len: usize) ?usize {
    const len = @min(step, prompt_len);
    if (len < prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS) return null;
    return len;
}

/// Commit the forwarded prefix of a prefill the client disconnected from
/// (error.Cancelled out of `Generator.initWithOptions`; `legacy_gen` was
/// never assigned). The partial KV in `slot.cache` is valid — every chunk
/// that ran was a real forward — so the next request sharing this prefix
/// skips exactly those chunks. The entry key is the forwarded prefix ONLY:
/// `full_prompt` beyond `cache.step` was never forwarded and must not ride
/// the key (a key longer than its KV is the alignment-error class).
///
/// Hybrids commit iff checkpoints were salvaged (`slot.cancelled_prefill`):
/// `initWithOptions` hands its captured stride checkpoints to the slot on
/// the abort, and they restore exactly like a normal finish's. KV-only
/// hybrid entries still restore as a cold miss ("hybrid miss") while
/// occupying an LRU slot, so a salvage-less hybrid prefill is declined —
/// the cancel landed before the first stride boundary. decode-phase cancels
/// keep their checkpoints in the live Generator and commit through the
/// normal arm above.
fn commitCancelledPrefillSlot(slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache) void {
    const salvage = &slot.cancelled_prefill;
    // Hybrid restore requires SSM checkpoints; a checkpoint-less hybrid
    // entry restores as a cold miss ("hybrid miss") while occupying an LRU
    // slot. Non-hybrids commit KV-only.
    if (slot.ssm_entries != null and salvage.checkpoints.len == 0) {
        log.debug("[hot-cache] cancelled prefill carried no stride checkpoints — a hybrid entry would restore as a miss; not committed\n", .{});
        return;
    }
    // The sink's `forwarded` is the authoritative length — `cache.step`
    // only advances when Generator init completes, so it reads 0 on every
    // aborted prefill.
    const len = cancelledPrefillCommitLen(salvage.forwarded, slot.full_prompt.len) orelse {
        log.debug("[hot-cache] cancelled prefill forwarded < {d} tokens — below the commit floor; not committed\n", .{prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS});
        return;
    };
    const cps: ?[]transformer_mod.SSMCheckpoint = if (salvage.checkpoints.len > 0) salvage.checkpoints else null;
    // Ownership of the checkpoints transfers to the cache unconditionally —
    // its error paths free them (#330 adjacent) — so detach from the slot
    // BEFORE the call or Slot.deinit frees them a second time.
    slot.cancelled_prefill = .{};
    const st = hc.commitWithMediaState(&slot.cache, slot.full_prompt[0..len], slot.has_tools, slot.media, slot.cache_key, cps, null, null, len, null) catch |err| {
        log.warn("[hot-cache] cancelled-prefill commit failed: {s}\n", .{@errorName(err)});
        return;
    };
    // Truthful outcome only: a budget decline must never print as a commit
    // (live: "skipped oversized" + "committed N/M" were the SAME
    // event and the cache looked healthy while a 122k session re-prefilled
    // ~95k tokens per retry).
    switch (st) {
        .ok => |n| log.info("[hot-cache] committed {d}/{d} prompt tokens from a cancelled prefill\n", .{ n, slot.full_prompt.len }),
        .disk_only => |n| log.info("[disk-cache] captured {d}/{d} prompt tokens from a cancelled prefill\n", .{ n, slot.full_prompt.len }),
        .kept_resident => |n| log.info("[hot-cache] kept resident {d}-token entry; oversized candidate declined\n", .{n}),
        .declined => {},
    }
}

// ── tests ──

test "DFlash cache payload is committed only when it spans the trunk prefix" {
    try testing.expect(dflashContextCoversPrefix(128, 128));
    try testing.expect(!dflashContextCoversPrefix(96, 128));
}

test "cancelled-prefill commit length: floor, clamp, and zero" {
    // A cancelled prefill only pays its way into the LRU once the forwarded
    // prefix is past the chat-template-prologue class (~dozens of tokens);
    // below the floor the entry is pollution, not saved work.
    try testing.expect(cancelledPrefillCommitLen(0, 1000) == null);
    try testing.expect(cancelledPrefillCommitLen(1, 1000) == null);
    try testing.expect(cancelledPrefillCommitLen(255, 1000) == null);
    try testing.expectEqual(@as(?usize, 256), cancelledPrefillCommitLen(256, 1000));
    try testing.expectEqual(@as(?usize, 300), cancelledPrefillCommitLen(300, 1000));
    // cache.step can never exceed the prompt (restore clamps to matched and
    // chunks stop at the tail); clamp defensively anyway so a bad step can
    // never key tokens the KV does not hold.
    try testing.expectEqual(@as(?usize, 1000), cancelledPrefillCommitLen(5000, 1000));
    // A short prompt is not worth an entry at any step.
    try testing.expect(cancelledPrefillCommitLen(50, 50) == null);
}

test "prefix-cache commit declines a pad-only generation, never a zero-token one" {
    // Bar: a zero-token answer still commits; only an all-pad generation is declined.
    try testing.expect(!commitDeclinesPadOnly(0, true));
    try testing.expect(!commitDeclinesPadOnly(0, false));
    try testing.expect(commitDeclinesPadOnly(3, true));
    try testing.expect(!commitDeclinesPadOnly(3, false));
}

test "heldTokens: prompt, forwarded tokens, the forwarded stop pair, then the spare" {
    const got = try heldTokens(testing.allocator, &.{ 1, 2 }, &.{ 3, 4, 5 }, &.{ 9, 8 }, 1);
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 9, 8, 0 }, got);
    const bare = try heldTokens(testing.allocator, &.{7}, &.{}, &.{}, 0);
    defer testing.allocator.free(bare);
    try testing.expectEqualSlices(u32, &.{7}, bare);
}

test "decode-end checkpoint: taken only where the live state is the committed prefix" {
    // Bar: a turn that generated past its prompt-end snapshot gets one at its committed end, nothing else does.
    try testing.expect(decodeEndCheckpointWanted(1000, 1200, 1200, 970));
    try testing.expect(decodeEndCheckpointWanted(1000, 1200, 1200, null));
    try testing.expect(!decodeEndCheckpointWanted(1000, 1000, 1000, 970));
    try testing.expect(!decodeEndCheckpointWanted(1000, 1200, 1201, 970));
    try testing.expect(!decodeEndCheckpointWanted(1000, 1200, 1199, 970));
    try testing.expect(!decodeEndCheckpointWanted(1000, 1200, 1200, 1200));
}

/// A scheduler with what a commit publishes to, and no cache of its own.
pub fn cacheScheduler(a: std.mem.Allocator) Scheduler {
    var sch: Scheduler = undefined;
    sch.allocator = a;
    sch.io = testing.io;
    sch.hot_prefix_cache = null;
    sch.valkey_tier = null;
    sch.metrics = null;
    sch.digest_mu = .init;
    sch.hot_cache_digests = &.{};
    sch.digest_residency = 0;
    sch.resident_hot_cache_bytes = .init(0);
    sch.reclaimable_hot_cache_bytes = .init(0);
    sch.hot_cache_parked_bytes = .init(0);
    sch.hot_cache_checked_out_bytes = .init(0);
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling_from = 0;
    sch.n_prefilling = 0;
    return sch;
}

/// A module whose snapshot is the ids it was last handed.
const DecodeEndFake = struct {
    const Self = @This();
    const Snap = struct {
        owner: *Self,
        ids: []u32,
        whole: bool = true,
    };
    allocator: std.mem.Allocator,
    state_len: usize = 0,
    last_ids: ?[]u32 = null,

    fn get(m: *anyopaque) *Self {
        return @ptrCast(@alignCast(m));
    }
    fn snapOf(h: plugin_abi.Handle) *Snap {
        return @ptrCast(@alignCast(h.?));
    }
    fn on(_: *anyopaque) callconv(.c) bool {
        return true;
    }
    fn bytes(_: *anyopaque, h: plugin_abi.Handle) callconv(.c) u64 {
        return @as(u64, snapOf(h).ids.len) * 8;
    }
    fn describe(_: *anyopaque, h: plugin_abi.Handle, out: *plugin_abi.AuxSnapshotInfo) callconv(.c) plugin_abi.Verdict {
        const s = snapOf(h);
        out.* = .{ .n = s.ids.len, .ids = .of(s.ids), .prefix_key = 0x1234 };
        return .ok;
    }
    fn prefixKey(_: *anyopaque, ids: plugin_abi.Span(u32), _: plugin_abi.Array, out: *u64) callconv(.c) plugin_abi.Verdict {
        _ = ids;
        out.* = 0x1234;
        return .ok;
    }
    fn beginPrompt(m: *anyopaque, _: u32, prompt: plugin_abi.Span(u32), _: plugin_abi.Array, restored_at: u64, _: bool) callconv(.c) plugin_abi.Verdict {
        const f = get(m);
        if (restored_at != f.state_len or restored_at >= prompt.len) return plugin_abi.Verdict.refuse(.failed, "pos mismatch");
        if (f.last_ids) |old| f.allocator.free(old);
        f.last_ids = f.allocator.dupe(u32, prompt.slice()[0..restored_at]) catch return plugin_abi.Verdict.refuse(.failed, "oom");
        return .ok;
    }
    fn snapshot(m: *anyopaque, _: u32, out: *plugin_abi.Handle) callconv(.c) plugin_abi.Verdict {
        const f = get(m);
        const s = f.allocator.create(Snap) catch return plugin_abi.Verdict.refuse(.failed, "oom");
        s.* = .{ .owner = f, .ids = f.allocator.dupe(u32, f.last_ids.?) catch return plugin_abi.Verdict.refuse(.failed, "oom"), .whole = true };
        out.* = s;
        return .ok;
    }
    fn slice(m: *anyopaque, h: plugin_abi.Handle, len: u64, out: *plugin_abi.Handle) callconv(.c) plugin_abi.Verdict {
        const f = get(m);
        const src = snapOf(h);
        const n = @min(src.ids.len, @as(usize, @intCast(len)));
        if (n == 0) return plugin_abi.Verdict.refuse(.unsupported, "empty");
        const s = f.allocator.create(Snap) catch return plugin_abi.Verdict.refuse(.failed, "oom");
        s.* = .{ .owner = f, .ids = f.allocator.dupe(u32, src.ids[0..n]) catch return plugin_abi.Verdict.refuse(.failed, "oom"), .whole = false };
        out.* = s;
        return .ok;
    }
    fn free(_: *anyopaque, h: plugin_abi.Handle) callconv(.c) void {
        const s = snapOf(h);
        const a = s.owner.allocator;
        a.free(s.ids);
        a.destroy(s);
    }
    fn restoreAt(_: *anyopaque, _: u32, _: plugin_abi.Handle, _: u64) callconv(.c) plugin_abi.Verdict {
        return .ok;
    }
    fn exportArrays(_: *anyopaque, h: plugin_abi.Handle, out: *plugin_abi.AuxExport) callconv(.c) plugin_abi.Verdict {
        if (!snapOf(h).whole) return plugin_abi.Verdict.refuse(.failed, "Dsv41SnapshotSliced");
        out.tensor_len = 0;
        out.names_len = 0;
        out.header_len = 0;
        return .ok;
    }
    const hooks: plugin_abi.AuxHooks = .{
        .reserve = undefined,
        .commit = undefined,
        .snapshot = &snapshot,
        .restore_at = &restoreAt,
        .slice = &slice,
        .handoff = undefined,
        .free = &free,
        .bytes = &bytes,
        .enabled = &on,
        .describe = &describe,
        .prefix_key = &prefixKey,
        .begin_prompt = &beginPrompt,
        .import_plan = undefined,
        .export_arrays = &exportArrays,
        .import_arrays = undefined,
    };
    const cache_hooks: plugin_abi.CacheHooks = .{ .aux = &hooks };
    const weights: plugin_abi.WeightHooks = .{};
    const table: plugin_abi.ModelTable = .{
        .name = .of("decode_end_fake"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = &cache_hooks,
        .weights = &weights,
    };
};

test "commitModuleDecodeEnd: preserves whole snapshots across Phase 2 stop, DSpark stop, and length turns" {
    var prompt = [_]u32{ 1, 2, 3, 4 };
    const eos = [_]u32{99};
    const next_turn = [_]u32{ 1, 2, 3, 4, 10, 11, 99, 77, 78 };

    var fake: DecodeEndFake = .{ .allocator = testing.allocator };
    defer if (fake.last_ids) |old| testing.allocator.free(old);
    var bound: plugin_driver.Bound = .{ .table = &DecodeEndFake.table, .model = &fake };
    var xfm: transformer_mod.Transformer = undefined;
    xfm.plugin = &bound;
    const binding = prefix_cache_mod.ModuleBinding.init(&xfm).?;

    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    var slot: Slot = undefined;
    slot.full_prompt = &prompt;
    slot.vision_embeddings = null;
    slot.media = &.{};
    slot.has_tools = false;
    slot.cache.config = .dense;
    slot.cache_key = 1;
    slot.session = 1;

    // 1. Phase 2 / drain [stop]: forwarded {EOS=99} (len=1) -> whole snapshot at prompt + reply + EOS.
    {
        var hc = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 4);
        defer hc.deinit();
        fake.state_len = 7; // prompt(4) + reply(2) + EOS(1)
        var gen: Generator = undefined;
        gen.penalty_counts = .{};
        gen.generated_ids = .empty;
        defer gen.generated_ids.deinit(testing.allocator);
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 10, 11 });
        gen.unforwarded_tail = 0;
        gen.forwarded_stop = .{ 99, 0 };
        gen.forwarded_stop_len = 1;
        gen.eos_token_ids = &eos;
        gen.ctx.plugin_slot = 1;

        commitModuleDecodeEnd(&sch, &slot, &gen, binding, &hc, 1);
        const hit = hc.findWholeModuleMatch(binding, &next_turn, false, &.{}, null, .dense) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 7), hit.n);
        const tail_snap = hc.entries.items[0].module.?.snapshot.?;
        var exp: plugin_abi.AuxExport = .{};
        try testing.expect(plugin_driver.auxExportArrays(binding.xfm, tail_snap, &exp).isOk());
    }

    // 2. [length] (max_tokens): no EOS, no stop -> whole snapshot at prompt + reply.
    {
        var hc = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 4);
        defer hc.deinit();
        fake.state_len = 6; // prompt(4) + reply(2)
        var gen: Generator = undefined;
        gen.penalty_counts = .{};
        gen.generated_ids = .empty;
        defer gen.generated_ids.deinit(testing.allocator);
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 10, 11 });
        gen.unforwarded_tail = 0;
        gen.forwarded_stop_len = 0;
        gen.eos_token_ids = &eos;
        gen.ctx.plugin_slot = 1;

        commitModuleDecodeEnd(&sch, &slot, &gen, binding, &hc, 1);
        const hit = hc.findWholeModuleMatch(binding, &next_turn, false, &.{}, null, .dense) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 6), hit.n);
        const tail_snap = hc.entries.items[0].module.?.snapshot.?;
        var exp: plugin_abi.AuxExport = .{};
        try testing.expect(plugin_driver.auxExportArrays(binding.xfm, tail_snap, &exp).isOk());
    }

    // 3. Phase 1 pipelined [stop]: forwarded {EOS=99, lookahead=88} (len=2) -> whole snapshot at 8 tokens, exportable.
    {
        var hc = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 4);
        defer hc.deinit();
        fake.state_len = 8; // prompt(4) + reply(2) + EOS(1) + lookahead(1)
        var gen: Generator = undefined;
        gen.penalty_counts = .{};
        gen.generated_ids = .empty;
        defer gen.generated_ids.deinit(testing.allocator);
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 10, 11 });
        gen.unforwarded_tail = 0;
        gen.forwarded_stop = .{ 99, 88 };
        gen.forwarded_stop_len = 2;
        gen.eos_token_ids = &eos;
        gen.ctx.plugin_slot = 1;

        commitModuleDecodeEnd(&sch, &slot, &gen, binding, &hc, 1);
        const entry = &hc.entries.items[0];
        try testing.expectEqual(@as(usize, 8), entry.tokens.len);
        const tail_snap = entry.module.?.snapshot.?;
        var exp: plugin_abi.AuxExport = .{};
        try testing.expect(plugin_driver.auxExportArrays(binding.xfm, tail_snap, &exp).isOk());
    }
}

test "commitPromptBoundary: a prompt is in the cache before its answer, and leaves it with an all-pad one" {
    const a = testing.allocator;
    var prompt = [_]u32{ 1, 2, 3, 4 };
    const next_turn = [_]u32{ 1, 2, 3, 4, 10, 11, 77 };
    for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ true, true } }) |case| {
        const pad_only, const failed = case;
        var fake: DecodeEndFake = .{ .allocator = a, .last_ids = try a.dupe(u32, prompt[0..3]) };
        defer a.free(fake.last_ids.?);
        var bound: plugin_driver.Bound = .{ .table = &DecodeEndFake.table, .model = &fake };
        var xfm: transformer_mod.Transformer = undefined;
        xfm.plugin = &bound;
        const binding = prefix_cache_mod.ModuleBinding.init(&xfm).?;
        var hc = prefix_cache_mod.HotPrefixCache.init(a, 4);
        defer hc.deinit();
        var sch = cacheScheduler(a);
        var lm: std.meta.Child(@FieldType(Slot, "model")) = undefined;
        lm.transformer = &xfm;
        var slot: Slot = undefined;
        slot.model = &lm;
        slot.prefix_cache = &hc;
        slot.module_boundary = null;
        slot.module_start = null;
        slot.error_code = null;
        slot.cancelled = .init(false);
        slot.was_pad_only = true;
        slot.cache_variant = 0;
        slot.full_prompt = &prompt;
        slot.vision_embeddings = null;
        slot.media = &.{};
        slot.has_tools = false;
        slot.cache.config = .dense;
        slot.cache_key = 1;
        slot.session = 1;
        slot.legacy_gen = @as(Generator, undefined);
        const gen = &slot.legacy_gen.?;
        gen.penalty_counts = .{};
        gen.generated_ids = .empty;
        defer gen.generated_ids.deinit(a);
        gen.unforwarded_tail = 0;
        gen.forwarded_stop_len = 0;
        gen.ctx.plugin_slot = 1;

        commitPromptBoundary(&sch, &slot);
        const waiting = hc.findWholeModuleMatch(binding, &prompt, false, &.{}, null, .dense) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 3), waiting.n);
        try testing.expect(hc.entries.items[0].module.?.answering);
        try testing.expectEqual(@intFromPtr(&slot), hc.entries.items[0].saved_by);

        try gen.generated_ids.appendSlice(a, &.{ 10, 11 });
        slot.was_pad_only = pad_only;
        slot.error_code = if (failed) "MlxError" else null;
        fake.state_len = 6;
        // The same-tick selection picks no all-pad slot.
        settleSlotCache(&sch, &slot, !pad_only);
        const prompt_hit = hc.findWholeModuleMatch(binding, &prompt, false, &.{}, null, .dense);
        const turn_hit = hc.findWholeModuleMatch(binding, &next_turn, false, &.{}, null, .dense);
        try testing.expectEqual(pad_only, prompt_hit == null);
        try testing.expectEqual(pad_only, turn_hit == null);
        if (pad_only) continue;
        try testing.expectEqual(waiting.entry_id, prompt_hit.?.entry_id);
        try testing.expectEqual(@as(usize, 6), turn_hit.?.n);
        for (hc.entries.items) |e| try testing.expect(!e.module.?.answering);
    }
}

test "commitPromptBoundary: a saved prompt that a request in line goes on from leaves last" {
    const a = testing.allocator;
    var prompts = [_][4]u32{ .{ 1, 2, 3, 4 }, .{ 5, 6, 7, 8 }, .{ 9, 10, 11, 12 } };
    var turns = [_][6]u32{ .{ 1, 2, 3, 4, 20, 21 }, .{ 5, 6, 7, 8, 20, 21 } };
    const Case = enum { none, first, both, skips, cancelled, prefilling, far };
    for (std.enums.values(Case)) |case| {
        var fake: DecodeEndFake = .{ .allocator = a };
        var bound: plugin_driver.Bound = .{ .table = &DecodeEndFake.table, .model = &fake };
        var xfm: transformer_mod.Transformer = undefined;
        xfm.plugin = &bound;
        const binding = prefix_cache_mod.ModuleBinding.init(&xfm).?;
        var hc = prefix_cache_mod.HotPrefixCache.init(a, 2);
        defer hc.deinit();
        var sch = cacheScheduler(a);
        defer sch.pending.deinit(a);
        var lm: std.meta.Child(@FieldType(Slot, "model")) = undefined;
        lm.transformer = &xfm;
        var slots: [5]Slot = undefined;
        for (&slots, 0..) |*slot, i| {
            slot.model = &lm;
            slot.prefix_cache = &hc;
            slot.module_boundary = null;
            slot.error_code = null;
            slot.cancelled = .init(false);
            slot.skip_prefix_cache = false;
            slot.cache_variant = 0;
            slot.full_prompt = if (i < 3) &prompts[i] else &turns[i - 3];
            slot.vision_embeddings = null;
            slot.media = &.{};
            slot.ssm_entries = null;
            slot.has_tools = false;
            slot.cache.config = .dense;
            slot.cache_key = 1;
            slot.session = 0;
            slot.legacy_gen = @as(Generator, undefined);
            slot.legacy_gen.?.ctx.plugin_slot = 1;
        }
        for (slots[0..3], 0..) |*slot, i| {
            // The third prompt is saved while the next turns of the others wait.
            if (i == 2) switch (case) {
                .none => {},
                .prefilling => {
                    sch.prefilling[0] = &slots[3];
                    sch.n_prefilling = 1;
                },
                else => {
                    slots[4].full_prompt = if (case == .far) &prompts[2] else &turns[1];
                    if (case == .far) for (0..AWAITED_MAX) |_| try sch.pending.append(a, &slots[4]);
                    slots[3].skip_prefix_cache = case == .skips;
                    slots[3].cancelled = .init(case == .cancelled);
                    try sch.pending.append(a, &slots[3]);
                    if (case == .both) try sch.pending.append(a, &slots[4]);
                },
            };
            fake.last_ids = slot.full_prompt[0..3];
            commitPromptBoundary(&sch, slot);
            // Its answer ended.
            if (slot.module_boundary) |b| hc.holdModuleBoundary(b, false);
        }
        const kept = for (prompts[0..2], 0..) |*p, i| {
            if (hc.findWholeModuleMatch(binding, p, false, &.{}, null, .dense) != null) break i;
        } else return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, if (case == .first or case == .both or case == .prefilling) 0 else 1), kept);
        try testing.expect(hc.findWholeModuleMatch(binding, &prompts[2], false, &.{}, null, .dense) != null);
    }
}

test "mtpStashSettleWanted: settles only when the stash lands on the committed prefix or its one-row tail" {
    const max = std.math.maxInt(usize);
    // Exact one-row tail (normal EOS / max_tokens / lookup ending with last_hidden).
    try testing.expect(mtpStashSettleWanted(0, 100, 4, 105, true, true));
    try testing.expect(!mtpStashSettleWanted(0, 100, 4, 105, true, false));
    try testing.expect(!mtpStashSettleWanted(0, 100, 4, 105, false, true));
    // Exact flush onto total_len (no tail row needed).
    try testing.expect(mtpStashSettleWanted(0, 100, 4, 104, true, false));
    try testing.expect(mtpStashSettleWanted(0, 100, 4, 104, true, true));
    try testing.expect(!mtpStashSettleWanted(0, 100, 4, 104, false, true));
    // Gap from an earlier serial block or probe: settling would not make the snap adoptable.
    try testing.expect(!mtpStashSettleWanted(120800, 14099, 3, 134910, true, true));
    try testing.expect(!mtpStashSettleWanted(166453, 20825, 3, 187315, true, true));
    // Overshoot and empty stash.
    try testing.expect(!mtpStashSettleWanted(0, 100, 5, 104, true, true));
    try testing.expect(!mtpStashSettleWanted(0, 100, 0, 101, true, true));
    // Overflow safety.
    try testing.expect(!mtpStashSettleWanted(max, 1, 1, max, true, true));
    try testing.expect(!mtpStashSettleWanted(1, max, 1, max, true, true));
    try testing.expect(!mtpStashSettleWanted(0, max, 1, max, true, true));
}

test "mtpStashSettleWanted: settling a 1..6-token decode-end stash flips restore from skip to adopt" {
    const Plan = std.meta;
    for ([_]usize{ 0, 163616 }) |base_pos| {
        const off0: usize = 2833;
        for (1..7) |n| {
            const total_len = base_pos + off0 + n + 1;
            // Before settling, the snapshot ends n+1 short and decode-end restore skips it.
            try testing.expect(!prefix_cache_mod.specCarriesOneRow(base_pos, off0, total_len, true));
            try testing.expectEqual(
                Plan.Tag(prefix_cache_mod.SpecAdopt).skip,
                Plan.activeTag(prefix_cache_mod.specAdoptPlan(base_pos, off0, total_len, true, true)),
            );
            // Settling the stash lands one row before total_len so carry + adopt succeed.
            try testing.expect(mtpStashSettleWanted(base_pos, off0, n, total_len, true, true));
            const settled = off0 + n;
            try testing.expectEqual(total_len, base_pos + settled + 1);
            try testing.expect(prefix_cache_mod.specCarriesOneRow(base_pos, settled, total_len, true));
            const adopted = prefix_cache_mod.specAdoptPlan(base_pos, settled, total_len - 1, true, true);
            try testing.expectEqual(Plan.Tag(prefix_cache_mod.SpecAdopt).head, Plan.activeTag(adopted));
            try testing.expectEqual(settled, adopted.head);
        }
    }
}

test "commitSlotIfApplicable: settles pending mtp_hist_stash for tail_hidden and drops swallowed MLX error latch" {
    const cache_ops = @import("kv/cache_ops.zig");
    const plugin_head = @import("plugin/head.zig");
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const FakeMtpHead = struct {
        s: mlx.mlx_stream,
        fail_with_latch: bool = false,
        calls: usize = 0,
        last_rows: u32 = 0,
        last_pos: u32 = 0,

        fn get(m: *anyopaque) *@This() {
            return @ptrCast(@alignCast(m));
        }
        fn forward(m: *anyopaque, f: *const plugin_abi.Forward, out: *plugin_abi.ForwardOut) callconv(.c) plugin_abi.Verdict {
            const self = get(m);
            self.calls += 1;
            self.last_rows = f.rows;
            self.last_pos = f.positions.slice()[0];
            if (self.fail_with_latch) {
                var src = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(src);
                var bad = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(bad);
                _ = mlx.mlx_zeros(&src, &[_]c_int{3}, 1, .float32, self.s);
                _ = mlx.mlx_reshape(&bad, src, &[_]c_int{2}, 1, self.s);
                return plugin_abi.Verdict.refuse(.failed, "injected_mtp_error");
            }
            const cs: *cache_ops.Slot = @ptrCast(@alignCast(f.caches.slice()[0].?));
            var kv = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kv);
            if (mlx.mlx_zeros(&kv, &[_]c_int{ 1, 1, @intCast(f.rows), 4 }, 4, .float32, self.s) != 0)
                return plugin_abi.Verdict.refuse(.failed, "zeros");
            var dv = cs.kv.update(0, kv, kv, self.s, 0) catch return plugin_abi.Verdict.refuse(.failed, "kv_update");
            dv.deinit();
            var hid = mlx.mlx_array_new();
            if (mlx.mlx_zeros(&hid, &[_]c_int{ 1, @intCast(f.rows), 4 }, 3, .float32, self.s) != 0) {
                _ = mlx.mlx_array_free(hid);
                return plugin_abi.Verdict.refuse(.failed, "hidden");
            }
            out.hidden = .{ .ctx = hid.ctx };
            return .ok;
        }

        const head_hooks: plugin_abi.HeadHooks = .{
            .load = undefined,
            .activate = undefined,
            .release = undefined,
            .forward = &forward,
            .truncate = undefined,
            .adopt = undefined,
            .mark = undefined,
            .draft_select = undefined,
            .bill = undefined,
        };
        const cache_hooks: plugin_abi.CacheHooks = .{};
        const weights: plugin_abi.WeightHooks = .{};
        const table: plugin_abi.ModelTable = .{
            .name = .of("commit_mtp_fake"),
            .claims = undefined,
            .parse = undefined,
            .free_parsed = undefined,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = undefined,
            .cache = &cache_hooks,
            .weights = &weights,
        };
    };

    const runCase = struct {
        fn run(alloc: std.mem.Allocator, stream: mlx.mlx_stream, fail_with_latch: bool) !void {
            var fake: FakeMtpHead = .{ .s = stream, .fail_with_latch = fail_with_latch };
            var bound: plugin_driver.Bound = .{ .table = &FakeMtpHead.table, .model = &fake };
            var head: plugin_head.Head = .{ .s = stream, .bound = &bound, .hooks = &FakeMtpHead.head_hooks };

            var xfm: transformer_mod.Transformer = undefined;
            xfm.s = stream;
            xfm.plugin = null;
            xfm.allocator = alloc;

            var hc = prefix_cache_mod.HotPrefixCache.init(alloc, 4);
            defer hc.deinit();

            var sch = cacheScheduler(alloc);

            var prompt = [_]u32{ 1, 2, 3, 4 };
            var trunk_kv = try transformer_mod.KVCache.init(alloc, 1);
            defer trunk_kv.deinit();
            {
                var k = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(k);
                try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 1, 7, 4 }, 4, .float32, stream));
                var dv = try trunk_kv.update(0, k, k, stream, 0);
                dv.deinit();
            }

            var mtp_ref: MtpCacheRef = .{ .plugin = try MtpCacheRef.PluginRef.init(alloc, 1) };
            defer mtp_ref.deinit();
            {
                var k = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(k);
                try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 1, 4, 4 }, 4, .float32, stream));
                var dv = try mtp_ref.plugin.kv.update(0, k, k, stream, 0);
                dv.deinit();
            }

            var stash_ids = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&stash_ids, &[_]c_int{2}, 1, .int32, stream));
            var stash_hid = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&stash_hid, &[_]c_int{ 1, 2, 4 }, 3, .float32, stream));
            var last_hid = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(last_hid);
            try mlx.check(mlx.mlx_zeros(&last_hid, &[_]c_int{ 1, 1, 4 }, 3, .float32, stream));

            var gen: Generator = undefined;
            gen.xfm = &xfm;
            gen.generated_ids = .empty;
            defer gen.generated_ids.deinit(alloc);
            try gen.generated_ids.appendSlice(alloc, &.{ 10, 11, 12 });
            gen.unforwarded_tail = 0;
            gen.forwarded_stop_len = 0;
            gen.ssm_checkpoint_alloc = null;
            gen.dflash_ctx = null;
            gen.ring_tail = null;
            gen.ctx.mrope_pos = null;
            gen.mtp = .{ .plugin = &head };
            gen.mtp_cache = mtp_ref;
            gen.mtp_position_base = 0;
            gen.mtp_head_released = false;
            gen.has_last_hidden = true;
            gen.last_hidden = last_hid;
            gen.mtp_hist_stash = .{
                .ids = stash_ids,
                .hidden = stash_hid,
                .n = 2,
                .off0 = 4,
            };
            gen.mtp_hist_stash.?.host_ids[0] = 10;
            gen.mtp_hist_stash.?.host_ids[1] = 11;

            var lm: std.meta.Child(@TypeOf(@as(Slot, undefined).model)) = undefined;
            lm.transformer = &xfm;

            var slot: Slot = undefined;
            slot.allocator = alloc;
            slot.model = &lm;
            slot.prefix_cache = &hc;
            slot.module_boundary = null;
            slot.module_start = null;
            slot.error_code = null;
            slot.was_pad_only = false;
            slot.cache_variant = 0;
            slot.full_prompt = &prompt;
            slot.moe_seq_offset = 0;
            slot.ssm_entries = null;
            slot.has_tools = false;
            slot.media = &.{};
            slot.cache_key = 1;
            slot.session = 1;
            slot.cache = trunk_kv;
            slot.legacy_gen = gen;
            defer {
                if (slot.legacy_gen.?.mtp_hist_stash) |*st| st.deinit();
                slot.legacy_gen.?.generated_ids.deinit(alloc);
                // Avoid double-deinit on the local `gen`/`trunk_kv`/`mtp_ref` copies.
                gen.generated_ids = .empty;
                trunk_kv = slot.cache;
                mtp_ref = slot.legacy_gen.?.mtp_cache.?;
            }

            try testing.expect(!mlx.errorPending());
            commitSlotIfApplicable(&sch, &slot);
            try testing.expect(!mlx.errorPending());
            try testing.expectEqual(@intFromPtr(&slot), hc.entries.items[0].saved_by);
            try testing.expectEqual(@as(usize, 1), fake.calls);
            try testing.expectEqual(@as(u32, 2), fake.last_rows);
            try testing.expectEqual(@as(u32, 4), fake.last_pos);
            try testing.expect(slot.legacy_gen.?.mtp_hist_stash == null);
            try testing.expectEqual(@as(usize, 1), hc.entries.items.len);

            if (fail_with_latch) {
                try testing.expect(hc.entries.items[0].mtp == null);
            } else {
                const mtp = hc.entries.items[0].mtp orelse return error.TestUnexpectedResult;
                try testing.expectEqual(@as(usize, 6), mtp.snapshot.step);
                try testing.expect(mtp.tail_hidden != null);
            }
        }
    }.run;

    try runCase(a, s, false);
    try runCase(a, s, true);
}

// A cache variant's KV, in RAM or on SSD, serves that variant's requests and no other's.
test "commitSlotIfApplicable: a variant's KV is reused under that variant only" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path: [512]u8 = undefined;
    const base = path[0..try tmp.dir.realPath(testing.io, &path)];

    var prompt: [600]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 1);
    var lm: @import("../../host/registry/registry.zig").LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    var cfg: @import("../../sdk/config/model.zig").ModelConfig = .{};
    cfg.num_hidden_layers = 1;
    var sch = cacheScheduler(a);
    // A group's hash fills all 64 bits.
    const group: u64 = 0xfedc_ba98_7654_3210;
    const cases = [_]struct { group: u64, adapter: u64, hit: bool }{
        .{ .group = 0, .adapter = 0, .hit = false },
        .{ .group = group + 1, .adapter = 0, .hit = false },
        .{ .group = 0, .adapter = 9, .hit = false },
        .{ .group = group, .adapter = 0, .hit = true },
    };
    // The second boot starts with an empty RAM cache and reads the SSD tier.
    for (0..2) |boot| {
        var hc = prefix_cache_mod.HotPrefixCache.init(a, 4);
        defer hc.deinit();
        hc.ssd_first = true;
        hc.disk = try @import("cache/ssd/disk_tier.zig").DiskTier.init(a, testing.io, base, "fp-variant", 0, 128);
        lm.prefix_cache = &hc;
        var params: @import("scheduler/params.zig").SubmitParams = .{ .model = &lm, .prompt_ids = &prompt, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .cache_group = group };
        if (boot == 0) {
            const slot = try Slot.init(a, testing.io, &cfg, params, .dense);
            defer slot.deinit();
            var k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k);
            try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 1, prompt.len, 4 }, 4, .float32, s));
            var view = try slot.cache.update(0, k, k, s, 0);
            view.deinit();
            slot.cancelled_prefill.forwarded = prompt.len;
            commitSlotIfApplicable(&sch, slot);
            hc.flushPendingDisk(s);
        }
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        for (cases) |c| {
            params.cache_group = c.group;
            params.adapter_id = c.adapter;
            const slot = try Slot.init(a, testing.io, &cfg, params, .dense);
            defer slot.deinit();
            // Admission's estimate of what is left to read keys the RAM entry the same way.
            if (boot == 0) try testing.expectEqual(c.hit, @import("prefill_interleave.zig").slotUncachedTail(slot) < prompt.len);
            const restored = try hc.lookupAndRestore(&slot.cache, &slot.moe_seq_offset, null, s, &prompt, false, &.{}, null, null);
            try testing.expectEqual(c.hit, restored.matched > 0);
        }
    }
}
