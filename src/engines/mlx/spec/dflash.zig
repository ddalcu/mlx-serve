//! DFlash block-drafter rounds: verify, copy, plain/pipelined policy rounds, parked taps.
const std = @import("std");
const gates = @import("gates.zig");
const DFLASH_GATE_WARMUP = gates.DFLASH_GATE_WARMUP;
const mlx = @import("../../../mlx/ffi.zig");
const transformer_mod = @import("../transformer.zig");
const tokenizer_mod = @import("../../../sdk/tokenizer/tokenizer.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const pld_index = @import("../../../sdk/spec/pld_index.zig");
const recall_mod = @import("recall.zig");
const spec_rounds = @import("../../../sdk/spec/rounds.zig");
const mtp_lookup = @import("mtp_lookup.zig");
const round_cost = @import("round_cost.zig");
const dflash_policy = @import("dflash/policy.zig");
const Transformer = transformer_mod.Transformer;
const Tokenizer = tokenizer_mod.Tokenizer;
const dflash_mod = @import("dflash/dflash.zig");
const plugin_driver = @import("../plugin/driver.zig");
const lilicorr_mod = @import("dflash/lilicorr.zig");
const testing = std.testing;
const CommittedArgmax = @import("verify.zig").CommittedArgmax;
const DFLASH_COPY_MATCH = @import("dflash_tree.zig").DFLASH_COPY_MATCH;
const DFLASH_COPY_WINDOW = @import("dflash_tree.zig").DFLASH_COPY_WINDOW;
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const Generator = @import("../generate/generator.zig").Generator;
const MTP_EV_EMA_BETA = @import("mtp/depth.zig").MTP_EV_EMA_BETA;
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const capAcceptedForTokenBudget = @import("verify.zig").capAcceptedForTokenBudget;
const dflashTraceEnabled = @import("mtp/trace.zig").dflashTraceEnabled;
const dflashTreeNodes = @import("dflash_tree.zig").dflashTreeNodes;
const filteredProbsBlock = @import("../sampling/spec_sampling.zig").filteredProbsBlock;
const mtp_acceptance = @import("../../../sdk/spec/mtp_acceptance.zig");
const mtp_mod = @import("../../../sdk/spec/mtp/mtp.zig");
const generate_mod = @import("../generate.zig");
const mtpBatchedAcceptGraph = @import("mtp/batched_graph.zig").mtpBatchedAcceptGraph;
const MtpBatchedGraph = @import("mtp/batched_graph.zig").MtpBatchedGraph;
const mtpDepthPolicy = @import("mtp/ev_plan.zig").mtpDepthPolicy;
const probsAllPositions = @import("../sampling/spec_sampling.zig").probsAllPositions;
const probsAtLastPos = @import("../sampling/spec_sampling.zig").probsAtLastPos;
const sampleFromProbs = @import("../sampling/spec_sampling.zig").sampleFromProbs;
const seedKey = @import("../sampling/lazy.zig").seedKey;
const selectorQRow = @import("../sampling/spec_sampling.zig").selectorQRow;
const sliceProbRow = @import("../sampling/spec_sampling.zig").sliceProbRow;
const specDecodeUnsupported = @import("verify.zig").specDecodeUnsupported;
const verifyArgmax = @import("verify.zig").verifyArgmax;


fn embedTrunk(ctx: *const anyopaque, ids: mlx.mlx_array) anyerror!mlx.mlx_array {
    const xfm: *const transformer_mod.Transformer = @ptrCast(@alignCast(ctx));
    return xfm.rawEmbedding(ids);
}

/// Step-based generator. Call `init` to prefill, then `next` per token.
/// Uses a fully-lazy async pipeline matching mlx-lm: sample + next forward are
/// built as a single lazy computation graph, async_eval'd together. The GPU
/// never idles between token generation steps.
/// Initial per-position acceptance prior for zero-sync lazy rounds: sits between
/// prose and structured code so round 0 starts mid-block and adapts within 2-3 rounds.
pub const DFLASH_LAZY_PRIOR: f32 = 0.78;
/// Share of a plain step priced as sunk draft work on lazy rounds (which do not sync
/// mid-round to time the assistant forward separately).
pub const DFLASH_LAZY_DRAFT_SUNK_SHARE: f32 = 0.25;
/// Consecutive full-block accepts needed before probing a wider draft width.
pub const DFLASH_PROBE_STREAK: u8 = 2;
/// Minimum current draft width and overall acceptance EMA to jump straight to `m_draft`
/// on a full-accept streak (unlocks full block width quickly on code without widening prose).
pub const DFLASH_WIDE_JUMP_MIN_M: u32 = 3;
pub const DFLASH_WIDE_JUMP_MIN_ACC: f32 = 0.70;

/// A request's round-policy state (`dflash_policy.zig`).
pub const DflashPol = struct {
    calib: dflash_policy.Calibration = .{},
    /// Calibration for tail positions `k >= 1`, separate from `k == 0`.
    calib_tail: dflash_policy.Calibration = .{},
    acc: spec_rounds.Acceptance = .{ .prior = DFLASH_LAZY_PRIOR },
    probe_m: u32 = 0,
    full_streak: u8 = 0,
    drafting: dflash_policy.Drafting = .{},
    /// Verify exactly this many rows (t1 included) whenever the draft has them; 0 = the policy chooses.
    pin_rows: u32 = 0,
    /// Verify cost ladder shape for this target (`.glm` default; `.nemochonk` for flat dense+MXFP4 MoE).
    ladder: dflash_policy.VerifyLadder = .glm,
    /// What a plain tick costs on this machine at this context, from this request's own pipelined ticks.
    /// The shared round-cost table is no source: its plain cell folds transition ticks and, once stale,
    /// takes one outlier at half weight.
    plain: dflash_policy.PlainCost = .{},
    /// Realized MTP `ms/token` ratio-of-EMAs (`mtp_wall / mtp_tok`) measured during fallback
    /// stretches on this request (avoids `@min` bias when MTP emits 1..3 tokens/round).
    mtp_wall: f32 = 0,
    mtp_tok: f32 = 0,
    /// Measured wall time of the assistant draft + head + selector (sunk before verify width R is chosen).
    draft: dflash_policy.PlainCost = .{ .ms = 0, .seed = 3, .replace_prior = true },
    /// How copied continuations have fared.
    copy: dflash_policy.CopyStats = .{},
    /// Since the last pipelined plain tick ended; null once any other kind of round has run.
    plain_watch: ?io_util.Stopwatch = null,
    /// A served drafter's rounds are chosen here, on the ladder its load timed; null = no ladder yet: plain steps.
    rounds: ?spec_rounds.Controller = null,
    /// Set on the request a load times its ladder with: the rounds it runs, and when the last one ended.
    timing: ?spec_rounds.Timing = null,
    timing_watch: ?io_util.Stopwatch = null,
};

/// DFlash block-drafter step. ONE assistant forward proposes
/// `block_size - 1` drafts, conditioned on the trunk's cached
/// target_layer_ids hiddens (the per-request `dflash_ctx`); the trunk
/// verify over `[t1, drafts...]` follows the standard spec invariant
/// (`cache.step = prompt_len + emitted`, t1 NOT in cache on entry,
/// correction from ORIGINAL `verify_logits[accepted]`).
///
/// Rollback is an offset-only `cache.truncate` — legal because
/// `DflashModel.bind` restricts targets to the pure-KVCache standard
/// path (no SSM, no module-owned state), where a position's K/V depend
/// only on earlier positions (causal) and are identical whether computed
/// in a width-16 verify or any re-forward. No re-forward runs at all:
/// the next round's context comes from slicing THIS round's verify
/// captures to the committed prefix — exactly the reference's
/// `hidden_states[i+1][:, :n_accepted]`.
///
/// Drafts are greedy (argmax over the trunk lm_head on assistant
/// hiddens, anchor row DROPPED — reference `[:, 1:]`); sampled requests
/// use the same one-hot Leviathan acceptance the drafter/PLD paths use.
pub fn nextDflash(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    // The budget's last token is the previous verify's: emit it without a round. (A pipelined plain
    // stretch has no such token: its last one comes out of `next`.)
    if (!self.done and !self.spec_disabled_runtime and self.max_tokens -| self.completion_tokens == 1 and !self.has_pending_logits and !self.has_pending_token) {
        if (try self.checkStop()) return null;
        const tokens = try allocator.alloc(u32, 1);
        errdefer allocator.free(tokens);
        tokens[0] = self.next_token_id;
        try self.generated_ids.append(allocator, tokens[0]);
        self.advanceStep(1);
        self.unforwarded_tail = 1;
        self.done = true;
        self.finish_reason = "length";
        return DrafterStepResult{ .tokens = tokens, .accepted_tokens = 0 };
    }
    // The kv term is the same physics for either block decoder (one
    // forward, one KV read, shared across the block's rows), so a DFlash
    // round is an observation for it too — and on a DFlash-only server
    // it is the ONLY source.
    var dflash_kv_watch = io_util.Stopwatch.init(self.timer.io);
    // The round-cost table sees the same round: drafts = block - 1, or
    // 0 when the runtime gate fell back to serial (a serial sample is
    // the "no spec" candidate a width chooser needs).
    const dflash_gen_before = self.generated_ids.items.len;
    self.dflash_round_width = 0;
    // DFlash with `dflash_pol` never reads `round_cost`; when the model also has a resident
    // MTP head, keep DFlash's distinct cost curve out of MTP's shared `round_cost` table.
    self.dflash_unobserved = self.model_has_mtp and self.dflash_pol != null;
    const dflash_rounds_before: u64 = self.dflash_attempted + self.dflash_plain;
    var ran_mtp_handoff = false;
    defer if (!ran_mtp_handoff and !self.dflash_unobserved) {
        const ms = @as(f32, @floatFromInt(dflash_kv_watch.read())) / @as(f32, std.time.ns_per_ms);
        const emitted = self.generated_ids.items.len - dflash_gen_before;
        const post_warmup = dflash_rounds_before >= DFLASH_GATE_WARMUP;
        const wall = if (post_warmup) self.mtpRegimeWallMs(ms) else ms;
        self.specObserveRound(self.dflash_round_width, wall, @floatFromInt(emitted), post_warmup and emitted > 0, false);
    };
    if (self.done) return null;
    std.debug.assert(self.dflash != null);
    std.debug.assert(self.dflash_ctx != null);
    if (specDecodeUnsupported(self.sampling, self.logprobs_n)) return error.SpecDecodeUnsupported;

    if (self.completion_tokens >= self.max_tokens) {
        self.done = true;
        self.finish_reason = "length";
        return null;
    }

    if (self.spec_disabled_runtime) {
        const tok_opt = try self.next(allocator);
        if (tok_opt == null) return null;
        const tokens = try allocator.alloc(u32, 1);
        tokens[0] = tok_opt.?;
        return DrafterStepResult{ .tokens = tokens, .accepted_tokens = 0 };
    }

    // The round policy: a plain tick runs on the serial pipeline (or via the resident MTP head
    // on multi-round fallback stretches); every drafted round starts from the drained state.
    const mtp_fallback = self.dflashMtpFallbackActive();
    var policy_draft = true;
    var mtp_seed_round = false;
    if (self.dflash_pol) |*pol| {
        policy_draft = pol.drafting.shouldDraft();
        if (policy_draft and self.has_last_hidden and mtp_fallback) {
            // Returning from an MTP fallback stretch to a DFlash probe: drain MTP state and drop
            // `last_hidden` so normal DFlash runs with zero MTP capture overhead.
            try self.dflashDrainMtpToDflash(allocator);
            pol.acc = .{ .prior = DFLASH_LAZY_PRIOR };
            pol.full_streak = 0;
            pol.probe_m = 0;
        }
        // Only engage MTP on sustained fallback stretches (>= 8 rounds, leaving >= 7 rounds after
        // decrement) so transient 1..4-round dips stay on plain serial without paying the 1-round
        // seed + cold MTP warmup cost or poisoning `pol.mtp_wall` on winning DFlash requests.
        const MTP_MIN_FALLBACK_REMAINING: u32 = 7;
        if (!policy_draft and mtp_fallback and (pol.drafting.owed >= MTP_MIN_FALLBACK_REMAINING or (self.has_last_hidden and self.mtp_cache != null))) {
            // Round 1 of a fallback stretch runs `dflashPlainRound` below with `capture_mtp = true`
            // to seed `last_hidden` and an empty `mtp_cache`; remaining rounds serve via `nextMtp`.
            if (self.has_last_hidden and self.mtp_cache != null) {
                if (try self.checkStop()) return null;
                const mtp_watch = io_util.Stopwatch.init(self.timer.io);
                const res = try self.nextMtp(allocator);
                errdefer if (res) |r| allocator.free(r.tokens);
                try gates.dflashRetireMtpStandby(self, allocator);
                if (res) |r| {
                    const ms = @as(f32, @floatFromInt(mtp_watch.read())) / @as(f32, std.time.ns_per_ms);
                    self.dflash_mtp_rounds += 1;
                    self.dflash_mtp_stretch_rounds += 1;
                    if (self.dflash_mtp_stretch_rounds > 2 and r.tokens.len > 0 and std.math.isFinite(ms) and ms > 0) {
                        const tok_f: f32 = @floatFromInt(r.tokens.len);
                        const clamped = if (pol.mtp_wall > 0) @min(ms, 2.0 * pol.mtp_wall) else ms;
                        if (pol.mtp_tok <= 0) {
                            pol.mtp_wall = clamped;
                            pol.mtp_tok = tok_f;
                        } else {
                            pol.mtp_wall += 0.3 * (clamped - pol.mtp_wall);
                            pol.mtp_tok += 0.3 * (tok_f - pol.mtp_tok);
                        }
                    }
                }
                // Skip DFlash's defer observer: `nextMtp` already observed this round into `round_cost`.
                ran_mtp_handoff = true;
                return res;
            }
            mtp_seed_round = true;
            pol.plain_watch = null;
            if (self.has_pending_logits or self.has_pending_token) return try self.dflashLeavePipeline(allocator);
        } else {
            if (!policy_draft and self.dflashCanPipeline()) return try self.dflashPlainPipelined(allocator);
            pol.plain_watch = null;
            if (self.has_pending_logits or self.has_pending_token) return try self.dflashLeavePipeline(allocator);
        }
    } else if (self.has_pending_logits or self.has_pending_token) {
        return try self.dflashLeavePipeline(allocator);
    }

    var round_width: u32 = @max(self.dflash_block_size, 2) - 1;
    // The round policy replaces the serial fallback: a round with no drafts is the verify
    // forward at one row, so DFlash resumes whenever drafting pays again.
    if (self.dflash_pol != null and !policy_draft) round_width = 0;
    self.dflash_round_width = round_width;
    if (round_width == 0 and self.dflash_pol == null) {
        const tok_opt = try self.next(allocator);
        if (tok_opt == null) return null;
        const tokens = try allocator.alloc(u32, 1);
        tokens[0] = tok_opt.?;
        return DrafterStepResult{ .tokens = tokens, .accepted_tokens = 0 };
    }

    if (try self.checkStop()) return null; // t1 is this block's first emit: stop before drafting

    const xfm = self.xfm;
    const s = xfm.s;
    const model = self.dflash.?;
    const dctx = &self.dflash_ctx.?;
    // Drafts the assistant proposes (0 = a plain round) and drafts the verify carries: the policy may keep fewer.
    const m_draft: u32 = round_width;
    var m: u32 = m_draft;
    const t1: u32 = self.next_token_id;
    // On the moe/GDN path positions come from moe_seq_offset (cache.step
    // is a bookkeeping counter the model never reads there — same rule as
    // nextMtp); the standard path keeps cache.step as the anchor.
    const moe_path = self.xfm.moe_layers != null or plugin_driver.positionsOf(self.xfm) == .gdn;
    // A hybrid trunk (LFM2 DSpark) positions from moe_seq_offset too, but
    // its cache.step IS genuine (every token passes the attention layers),
    // so it keeps the truncate and only needs the offset + conv-state
    // rollback. Deciding the two independently is what keeps a partial
    // accept from either mis-positioning or double-counting.
    const hybrid_path = plugin_driver.positionsOf(self.xfm) == .hybrid;
    const anchor_pos: usize = if (moe_path or hybrid_path) self.ctx.moe_seq_offset.* else self.ctx.cache.step;
    const kv_step_snap = self.ctx.cache.step;
    // A drafted round reads the whole context: whatever the plain/MTP rounds parked joins it first.
    const had_pending = self.dflash_pending_rounds > 0;
    if (m_draft > 0) try self.dflashFlushPending(allocator);
    if (had_pending) dflash_kv_watch = io_util.Stopwatch.init(self.timer.io);
    std.debug.assert(dctx.absLen() + self.dflash_pending_rows == anchor_pos);

    const tracing = dflashTraceEnabled();
    var ph: io_util.Stopwatch = undefined;
    if (tracing) {
        ph = io_util.Stopwatch.init(self.timer.io);
        if (self.dflash_gap_watch) |*gw| self.dflash_trace.add(.gap, gw.read());
        self.dflash_gap_watch = null;
    }

    // Sampled requests accept through the full Leviathan ratio
    // min(1, p/q), so a GREEDY draft is a one-hot q — and at temperature
    // the target row is flat, which is exactly where min(1, p(argmax))
    // collapses. Drafting FROM the request's own distribution makes q
    // track p and keeps acceptance flat across temperature. Greedy
    // requests keep the argmax path untouched, so the byte-equality
    // guard is unaffected.
    // A row-exact trunk samples with the serial sampler's keys: drafts
    // drawn with the verify row's key, rows kept only while they match.
    const mode = self.dflashSamplingMode();
    const serial = mode.serial;
    const stochastic = mode.stochastic;
    // Prefix snapshots keep assistant K/V without the LiLiCorr anchor, and a `.company`
    // re-arm starts on an empty window. A plain round supplies a fresh committed row for
    // the next draft in both cases.
    const empty_window = dctx.absLen() == dctx.base_pos and self.dflash_pending_rows == 0;
    if (m_draft == 0 or (model.lilicorr != null and dctx.anchor.ctx == null) or empty_window)
        return try self.dflashPlainRound(allocator, t1, serial, stochastic, mtp_seed_round);
    if (self.dflash_pol != null) if (try self.dflashCopyRound(allocator, t1, anchor_pos, kv_step_snap, serial, stochastic, tracing, &ph, dflash_kv_watch)) |res| return res;
    // DFlash2 path selector: when the sidecar ships one, drafts come from
    // the pairwise-scored path trace instead of per-position argmax /
    // block sampling. Greedy requests keep the byte-equality bar (a
    // selector draft only survives verify if it IS the trunk argmax);
    // stochastic requests sample the selector's own candidate softmax and
    // accept through min(1, p/q) with q read off the traced path —
    // exact by construction.
    const use_selector = model.selector != null;
    // DSpark: the block's base logits are position-parallel, but each
    // position's draft is picked from logits CORRECTED by the token
    // drafted at the previous one (the Markov bigram bias). Chaining it
    // is what the head is for — dropping it drafts every position from
    // an uncorrected distribution the sidecar was never trained to emit.
    const use_markov = model.markov != null;
    const tree_round = use_selector and !use_markov and (serial or !stochastic) and xfm.specTreeSupported() and self.dflash_pol == null;
    // A continuation the context backs long enough to fill the tree is
    // verified as the round's chain, with no assistant forward.
    if (tree_round and self.dflash_copy_silent > 0) {
        self.dflash_copy_silent -= 1;
    } else if (tree_round) {
        const prompt = self.prompt_ids_owned;
        const gen = self.generated_ids.items;
        const committed = try allocator.alloc(u32, @min(prompt.len + gen.len + 1, DFLASH_COPY_WINDOW));
        defer allocator.free(committed);
        pld_index.tailWindow(committed, prompt, gen, t1);
        var tree_copy: ?[]const u32 = null;
        if (pld_index.backedCopy(committed, dflashTreeNodes(m), DFLASH_COPY_MATCH)) |c| {
            if (c.draft.len == dflashTreeNodes(m)) tree_copy = c.draft;
        }
        var from_record = false;
        if (tree_copy == null) {
            // Recall: the context backs no continuation — the persistent
            // record may (a reply this model wrote before, a re-sent turn).
            // Same tree round, same verify; the record's own confidence bar
            // (DFLASH_COPY_MATCH of match behind the copy) mirrors the
            // in-context one, and its landing bands observe.
            if (self.recallArm()) |rd| {
                if (self.recallAsk(committed, dflashTreeNodes(m))) |copy| {
                    if (copy.len == dflashTreeNodes(m) and rd.last_match >= DFLASH_COPY_MATCH) {
                        tree_copy = copy;
                        from_record = true;
                    }
                }
            }
        }
        if (tree_copy) |chain| {
            const res = try self.dflashTreeRound(allocator, model, dctx, null, null, t1, m, anchor_pos, kv_step_snap, serial, chain);
            if (from_record) {
                if (self.recall) |*rd| rd.observe(@intCast(chain.len), @intCast(res.accepted_tokens), self.recall_round);
                self.dflash_recalls += 1;
            }
            return res;
        }
    }

    // ── Phase 1: one assistant forward drafts all m tokens ──
    // Row mapping is the export's convention (`anchor_row_drafts`):
    // DFlash reads mask rows 1..bs-1 (anchor row dropped), DSpark reads
    // ALL rows starting at the anchor — so DSpark needs only m noise rows
    // for the same m drafts and the same verify width.
    const lazy_rerank = use_selector and !use_markov and !stochastic and !serial and
        self.dflash_pol != null and model.rerank_coarse != null and
        model.lilicorr == null and !model.config.anchor_row_drafts and mlx.streamIsGpu(s);
    var m_plan: u32 = m_draft;
    if (lazy_rerank) {
        m_plan = dflashLazyPlanWidth(&self.dflash_pol.?, m_draft, self.dflashPlainMs());
        m = m_plan;
        self.dflash_round_width = m;
    }

    const noise_rows: u32 = if (model.lilicorr != null)
        model.config.block_size
    else if (model.config.anchor_row_drafts)
        m_draft
    else if (lazy_rerank and model.config.is_causal)
        m_plan + 1
    else
        m_draft + 1;
    const noise_ids = try allocator.alloc(i32, noise_rows);
    defer allocator.free(noise_ids);
    noise_ids[0] = @intCast(t1);
    for (noise_ids[1..]) |*v| v.* = @intCast(model.config.mask_token_id);
    const noise_shape = [_]c_int{ 1, @intCast(noise_rows) };
    const noise_input = mlx.mlx_array_new_data(noise_ids.ptr, &noise_shape, 2, .int32);
    defer _ = mlx.mlx_array_free(noise_input);
    // RAW table rows — no embed norm, no scale (the DFlash contract).
    const noise_embeds = try xfm.rawEmbedding(noise_input);
    defer _ = mlx.mlx_array_free(noise_embeds);

    const blk_hidden = try dflash_mod.forwardBlock(model, dctx, noise_embeds, anchor_pos);
    defer _ = mlx.mlx_array_free(blk_hidden);
    if (tracing) {
        try mlx.check(mlx.mlx_array_eval(blk_hidden));
        self.dflash_trace.add(.assist, ph.read());
        ph.reset();
    }
    if (lazy_rerank) {
        const lazy_ids = try dflash_mod.selectPathLazyRerank(model, xfm, blk_hidden, m_plan, t1, s);
        defer _ = mlx.mlx_array_free(lazy_ids);
        // Kick off assist + 4-bit NAX rerank + fused selector immediately so it overlaps CPU verify graph build.
        const kick = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(kick);
        _ = mlx.mlx_vector_array_append_value(kick, lazy_ids);
        try mlx.check(mlx.mlx_async_eval(kick));
        if (tracing) {
            try mlx.check(mlx.mlx_array_eval(lazy_ids));
            self.dflash_trace.add(.head, ph.read());
            ph.reset();
        }
        return try self.dflashVerify(allocator, .{
            .t1 = t1,
            .m = m_plan,
            .m_draft = m_draft,
            .anchor_pos = anchor_pos,
            .kv_step_snap = kv_step_snap,
            .serial = serial,
            .stochastic = stochastic,
            .tracing = tracing,
            .ph = &ph,
            .watch = dflash_kv_watch,
            .draft_ids = lazy_ids,
            .sel_path = null,
            .draft_q = .{ .ctx = null },
        });
    }
    const pre_sliced = model.lilicorr == null and !model.config.anchor_row_drafts;
    var blk_for_head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_for_head);
    if (pre_sliced) {
        const bsh = mlx.getShape(blk_hidden);
        try mlx.check(mlx.mlx_slice(&blk_for_head, blk_hidden, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, 1 + @as(c_int, @intCast(m_draft)), bsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&blk_for_head, blk_hidden));
    }
    const draft_logits_all = try model.draftLogits(xfm, blk_for_head);
    defer _ = mlx.mlx_array_free(draft_logits_all);

    if (model.lilicorr) |*hd| {
        const slots: u32 = model.config.block_size - 1;
        if (m > slots) m = slots;
        var slot_logits = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slot_logits);
        const vocab = mlx.getShape(draft_logits_all)[2];
        const start = [_]c_int{ 0, 1, 0 };
        const stop = [_]c_int{ 1, 1 + @as(c_int, @intCast(slots)), vocab };
        const strides = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&slot_logits, draft_logits_all, &start, 3, &stop, 3, &strides, 3, s));
        const ids = try hd.draft(allocator, .{ .ctx = xfm, .call = embedTrunk }, dctx.anchor, blk_hidden, slot_logits, m);
        defer allocator.free(ids);
        const ids_i32 = try allocator.alloc(i32, m);
        defer allocator.free(ids_i32);
        for (ids, ids_i32) |v, *dst| dst.* = @intCast(v);
        const row_shape = [_]c_int{ 1, @as(c_int, @intCast(m)) };
        const host_arr = mlx.mlx_array_new_data(ids_i32.ptr, &row_shape, 2, .int32);
        defer _ = mlx.mlx_array_free(host_arr);
        var lili_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lili_ids);
        try mlx.check(mlx.mlx_array_set(&lili_ids, host_arr));
        if (tracing) {
            try mlx.check(mlx.mlx_array_eval(lili_ids));
            self.dflash_trace.add(.head, ph.read());
            ph.reset();
        }
        return try self.dflashVerify(allocator, .{
            .t1 = t1,
            .m = m,
            .m_draft = m_draft,
            .anchor_pos = anchor_pos,
            .kv_step_snap = kv_step_snap,
            .serial = serial,
            .stochastic = stochastic,
            .tracing = tracing,
            .ph = &ph,
            .watch = dflash_kv_watch,
            .draft_ids = lili_ids,
            .sel_path = null,
            .draft_q = .{ .ctx = null },
        });
    }

    // Slice the m draft rows: DFlash drops the anchor row (1..bs-1),
    // DSpark reads every row (0..m) — the anchor row IS draft 0.
    const dl_shape = mlx.getShape(draft_logits_all);
    var draft_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(draft_logits);
    if (pre_sliced) {
        try mlx.check(mlx.mlx_array_set(&draft_logits, draft_logits_all));
    } else {
        const row0: c_int = if (model.config.anchor_row_drafts) 0 else 1;
        const start = [_]c_int{ 0, row0, 0 };
        const stop = [_]c_int{ 1, row0 + @as(c_int, @intCast(m_draft)), dl_shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&draft_logits, draft_logits_all, &start, 3, &stop, 3, &strides, 3, s));
    }
    if (tree_round) {
        return try self.dflashTreeRound(allocator, model, dctx, blk_hidden, draft_logits, t1, m, anchor_pos, kv_step_snap, serial, &.{});
    }
    var sel_path: ?dflash_mod.SelectedPath = null;
    defer if (sel_path) |*sp| sp.deinit(allocator);
    var draft_q: mlx.mlx_array = .{ .ctx = null }; // [m, V] proposal density
    defer if (draft_q.ctx != null) {
        _ = mlx.mlx_array_free(draft_q);
    };
    var draft_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(draft_ids);
    if (use_markov) {
        const mh = &model.markov.?;
        const ids_i32 = try allocator.alloc(i32, m);
        defer allocator.free(ids_i32);
        var q_rows: ?[]mlx.mlx_array = null;
        defer if (q_rows) |rows| {
            for (rows) |r| _ = mlx.mlx_array_free(r);
            allocator.free(rows);
        };
        if (stochastic) {
            const rows = try allocator.alloc(mlx.mlx_array, m);
            for (rows) |*r| r.* = .{ .ctx = null };
            q_rows = rows;
        }
        var prev: u32 = t1;
        var step: u32 = 0;
        while (step < m) : (step += 1) {
            var base_row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(base_row);
            {
                const start = [_]c_int{ 0, @intCast(step), 0 };
                const stop = [_]c_int{ 1, @as(c_int, @intCast(step)) + 1, dl_shape[2] };
                const strides = [_]c_int{ 1, 1, 1 };
                try mlx.check(mlx.mlx_slice(&base_row, draft_logits, &start, 3, &stop, 3, &strides, 3, s));
            }
            const corrected = try mh.stepLogits(base_row, prev, s);
            defer _ = mlx.mlx_array_free(corrected);
            if (stochastic) {
                // Sample the step from the request's own filtered
                // distribution and keep the row as q — the accept ratio
                // and the reject residual both need the density the
                // draft was actually drawn from.
                const qrow = try filteredProbsBlock(corrected, self.sampling, s);
                var logq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(logq);
                try mlx.check(mlx.mlx_log(&logq, qrow, s));
                // Keyed like every other draw, so a seeded request drafts, and so emits, the same again.
                const key = seedKey(self.nextDraw());
                defer _ = mlx.mlx_array_free(key);
                var sampled = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sampled);
                try mlx.check(mlx.mlx_random_categorical(&sampled, logq, -1, key, s));
                try mlx.check(mlx.mlx_array_eval(sampled));
                const sd = mlx.mlx_array_data_int32(sampled) orelse return error.MlxArrayDataNull;
                prev = @intCast(sd[0]);
                q_rows.?[step] = qrow;
            } else {
                var amax = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(amax);
                try mlx.check(mlx.mlx_argmax_axis(&amax, corrected, 2, false, s));
                var as_i32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(as_i32);
                try mlx.check(mlx.mlx_astype(&as_i32, amax, .int32, s));
                try mlx.check(mlx.mlx_array_eval(as_i32));
                const ad = mlx.mlx_array_data_int32(as_i32) orelse return error.MlxArrayDataNull;
                prev = @intCast(ad[0]);
            }
            ids_i32[step] = @intCast(prev);
        }
        if (q_rows) |rows| {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (rows) |r| _ = mlx.mlx_vector_array_append_value(vec, r);
            draft_q = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&draft_q, vec, 0, s));
        }
        const row_shape = [_]c_int{ 1, @as(c_int, @intCast(m)) };
        const host_arr = mlx.mlx_array_new_data(ids_i32.ptr, &row_shape, 2, .int32);
        defer _ = mlx.mlx_array_free(host_arr);
        try mlx.check(mlx.mlx_array_set(&draft_ids, host_arr));
    } else if (use_selector) {
        // A serial-sampled request drafts the greedy path: over 20 seeds it
        // kept more drafts than paths scored with the verify rows' noise.
        const sel_temp: f32 = if (stochastic) self.sampling.temperature else 0.0;
        sel_path = try dflash_mod.selectPath(
            allocator,
            &model.selector.?,
            model.config.selector_top_k,
            blk_hidden,
            draft_logits,
            t1,
            sel_temp,
            self.prng.random(),
            s,
        );
        // The policy verifies the rows the selector's confidence pays for; none at all makes this a plain round.
        if (self.dflash_pol) |*pol| {
            const draft_ms = @as(f32, @floatFromInt(dflash_kv_watch.read())) / @as(f32, std.time.ns_per_ms);
            pol.draft.sample(draft_ms);
            m = self.dflashPolicyRows(&sel_path.?, m_draft) - 1;
            self.dflash_round_width = m;
            if (m == 0) {
                self.dflash_unobserved = true;
                const plain_watch = io_util.Stopwatch.init(self.timer.io);
                const plain = try self.dflashPlainRound(allocator, t1, serial, stochastic, false);
                // Measure the plain 1-row step itself so `pol.plain` learns the real machine speed
                // instead of staying stuck at the seeded prior while discarding every draft block.
                const plain_ms = @as(f32, @floatFromInt(plain_watch.read())) / @as(f32, std.time.ns_per_ms);
                pol.plain.sample(plain_ms);
                self.dflashRecordDrafted(1, dflash_kv_watch.read());
                return plain;
            }
        }
        const ids_i32 = try allocator.alloc(i32, m);
        defer allocator.free(ids_i32);
        for (sel_path.?.ids[0..m], ids_i32) |v, *d| d.* = @intCast(v);
        const row_shape = [_]c_int{ 1, @intCast(m) };
        const host_arr = mlx.mlx_array_new_data(ids_i32.ptr, &row_shape, 2, .int32);
        defer _ = mlx.mlx_array_free(host_arr);
        try mlx.check(mlx.mlx_array_set(&draft_ids, host_arr));
    } else {
        var draft_amax = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(draft_amax);
        try mlx.check(mlx.mlx_argmax_axis(&draft_amax, draft_logits, 2, false, s));
        try mlx.check(mlx.mlx_astype(&draft_ids, draft_amax, .int32, s));
    }
    if (tracing) {
        try mlx.check(mlx.mlx_array_eval(draft_ids));
        self.dflash_trace.add(.head, ph.read());
        ph.reset();
    }

    return try self.dflashVerify(allocator, .{
        .t1 = t1,
        .m = m,
        .m_draft = m_draft,
        .anchor_pos = anchor_pos,
        .kv_step_snap = kv_step_snap,
        .serial = serial,
        .stochastic = stochastic,
        .tracing = tracing,
        .ph = &ph,
        .watch = dflash_kv_watch,
        .draft_ids = draft_ids,
        .sel_path = if (sel_path) |*sp| sp else null,
        .draft_q = draft_q,
    });
}

/// What a DFlash round's verify needs from its draft: the drafts as an int32 `[1, m]` array, the selector's
/// path (its confidences and q) when there is one, and the density they were drawn from when sampled.
pub const VerifyIn = struct {
    t1: u32,
    m: u32,
    m_draft: u32,
    anchor_pos: usize,
    kv_step_snap: usize,
    serial: bool,
    stochastic: bool,
    tracing: bool,
    ph: *io_util.Stopwatch,
    watch: io_util.Stopwatch,
    draft_ids: mlx.mlx_array,
    sel_path: ?*dflash_mod.SelectedPath,
    draft_q: mlx.mlx_array,
};

pub const AcceptIn = struct {
    logits: mlx.mlx_array,
    draft_ids: mlx.mlx_array,
    draft_q: mlx.mlx_array = .{ .ctx = null },
    sel_path: ?*const dflash_mod.SelectedPath,
    m: u32,
    m_draft: u32,
    serial: bool,
    stochastic: bool,
};

pub const Accept = union(enum) {
    sampled: MtpBatchedGraph,
    picked: CommittedArgmax,

    pub fn deinit(self: *Accept) void {
        switch (self.*) {
            inline else => |*x| x.deinit(),
        }
    }

    pub fn appendEvalArrays(self: *const Accept, vec: mlx.mlx_vector_array) void {
        switch (self.*) {
            .sampled => |bg| {
                _ = mlx.mlx_vector_array_append_value(vec, bg.accept_p);
                if (bg.accept_q.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, bg.accept_q);
                _ = mlx.mlx_vector_array_append_value(vec, bg.corr_samples);
            },
            .picked => |p| _ = mlx.mlx_vector_array_append_value(vec, p.lazy()),
        }
    }
};

pub const Decision = struct { accepted: u32, next: u32 };

pub fn dflashAcceptGraph(self: *Generator, allocator: std.mem.Allocator, r: AcceptIn) !Accept {
    const s = self.xfm.s;
    const m = r.m;
    // Committed entries: masked like every other block decoder's.
    if (!r.stochastic) return .{ .picked = if (r.serial)
        try self.verifySerialSamples(r.logits, 1 + m)
    else
        try verifyArgmax(r.logits, self.sampling.suppress_mask, s) };

    const probs_all = try probsAllPositions(r.logits, self.sampling, s);
    defer _ = mlx.mlx_array_free(probs_all);

    const draft_arrs = try allocator.alloc(mlx.mlx_array, m);
    var draft_arrs_n: usize = 0;
    defer {
        for (draft_arrs[0..draft_arrs_n]) |arr| _ = mlx.mlx_array_free(arr);
        allocator.free(draft_arrs);
    }
    var draft_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(draft_flat);
    try mlx.check(mlx.mlx_reshape(&draft_flat, r.draft_ids, &[_]c_int{@intCast(m)}, 1, s));
    for (draft_arrs, 0..) |*slot, idx| {
        slot.* = mlx.mlx_array_new();
        draft_arrs_n = idx + 1;
        const idx_c: c_int = @intCast(idx);
        try mlx.check(mlx.mlx_slice(slot, draft_flat, &[_]c_int{idx_c}, 1, &[_]c_int{idx_c + 1}, 1, &[_]c_int{1}, 1, s));
    }

    var q_rows: ?[]mlx.mlx_array = null;
    var q_rows_n: usize = 0;
    defer if (q_rows) |rows| {
        for (rows[0..q_rows_n]) |arr| _ = mlx.mlx_array_free(arr);
        allocator.free(rows);
    };
    if (r.draft_q.ctx != null or r.sel_path != null) {
        const rows = try allocator.alloc(mlx.mlx_array, m);
        q_rows = rows;
        for (rows, 0..) |*slot, idx| {
            slot.* = if (r.draft_q.ctx != null)
                try sliceProbRow(r.draft_q, @intCast(idx), s)
            else
                try selectorQRow(r.sel_path.?, idx, r.m_draft, mlx.getShape(r.logits)[2], s);
            q_rows_n = idx + 1;
        }
    }

    return .{ .sampled = try mtpBatchedAcceptGraph(
        probs_all,
        draft_arrs,
        if (q_rows) |rows| rows else null,
        m,
        self.nextDraw(),
        s,
    ) };
}

pub fn dflashDecide(self: *Generator, accept: *Accept, t1: u32, drafts: []const u32, serial: bool) !Decision {
    const m = drafts.len;
    var accepted: u32 = 0;
    switch (accept.*) {
        .sampled => |*bg| {
            try mlx.check(mlx.mlx_array_eval(bg.accept_p));
            const p_data = mlx.mlx_array_data_float32(bg.accept_p) orelse return error.MlxArrayDataNull;
            var q_data: ?[]const f32 = null;
            if (bg.accept_q.ctx != null) {
                try mlx.check(mlx.mlx_array_eval(bg.accept_q));
                const q_ptr = mlx.mlx_array_data_float32(bg.accept_q) orelse return error.MlxArrayDataNull;
                q_data = q_ptr[0..m];
            }
            accepted = mtp_acceptance.exactPrefix(p_data[0..m], q_data, null, &self.prng);
        },
        .picked => |*p| {
            try mlx.check(mlx.mlx_array_eval(p.lazy()));
            const picked = try p.ids(1 + m);
            while (accepted < m and @as(u32, @intCast(picked[accepted])) == drafts[accepted]) accepted += 1;
        },
    }

    // A speculative verify may accept the whole block even when only a
    // few output positions remain. Cap the accepted prefix BEFORE cache
    // and assistant-context commit so every representation of the turn —
    // returned tokens, generated_ids, usage, KV and DFlash context — ends
    // at exactly max_tokens.
    accepted = capAcceptedForTokenBudget(accepted, self.completion_tokens, self.max_tokens);
    const cut = self.draftCut(t1, drafts[0..accepted]);
    if (cut) |i| accepted = @intCast(i);
    if (serial) self.sampling.draw = self.generated_ids.items.len + accepted + 2;
    if (cut != null) return .{ .accepted = accepted, .next = drafts[accepted] };

    switch (accept.*) {
        .sampled => |*bg| {
            try mlx.check(mlx.mlx_array_eval(bg.corr_samples));
            const corr = mlx.mlx_array_data_int32(bg.corr_samples) orelse return error.MlxArrayDataNull;
            return .{ .accepted = accepted, .next = @intCast(corr[accepted]) };
        },
        .picked => |*p| return .{ .accepted = accepted, .next = @intCast((try p.ids(1 + m))[accepted]) },
    }
}

pub fn dflashCommitTokens(self: *Generator, allocator: std.mem.Allocator, t1: u32, drafts: []const u32, d: Decision) ![]u32 {
    const tokens = try allocator.alloc(u32, 1 + d.accepted);
    errdefer allocator.free(tokens);
    tokens[0] = t1;
    @memcpy(tokens[1..], drafts[0..d.accepted]);
    try self.generated_ids.appendSlice(allocator, tokens);
    self.dflash_accepted_tokens += d.accepted;
    self.next_token_id = d.next;
    self.advanceStep(@intCast(tokens.len));
    self.dflash_stats.record(@intCast(drafts.len), d.accepted);
    return tokens;
}

pub const SamplingMode = struct { serial: bool, stochastic: bool };

pub fn dflashSamplingMode(self: *const Generator) SamplingMode {
    const serial = self.sampling.keyed and self.sampling.temperature > 0.01 and self.sampling.seed != null;
    return .{ .serial = serial, .stochastic = self.sampling.temperature > 0.01 and !serial };
}

/// Phases 2-4 of a DFlash round: verify `[t1, drafts]` with the layer taps, accept, roll back and commit.
pub fn dflashVerify(self: *Generator, allocator: std.mem.Allocator, r: VerifyIn) !DrafterStepResult {
    const xfm = self.xfm;
    const s = xfm.s;
    const model = self.dflash.?;
    const dctx = &self.dflash_ctx.?;
    const moe_path = xfm.moe_layers != null or plugin_driver.positionsOf(xfm) == .gdn;
    const hybrid_path = plugin_driver.positionsOf(xfm) == .hybrid;
    const t1 = r.t1;
    const m = r.m;
    const m_draft = r.m_draft;
    const anchor_pos = r.anchor_pos;
    const kv_step_snap = r.kv_step_snap;
    const serial = r.serial;
    const stochastic = r.stochastic;
    const tracing = r.tracing;
    const ph = r.ph;
    const dflash_kv_watch = r.watch;
    const draft_ids = r.draft_ids;
    const sel_path = r.sel_path;
    const draft_q = r.draft_q;
    const bs: u32 = m + 1;

    // ── Phase 2: verify input [t1, drafts...] — [1, bs] int32, lazy ──
    const t1_i32: i32 = @intCast(t1);
    const t1_shape = [_]c_int{ 1, 1 };
    const t1_arr = mlx.mlx_array_new_data(&t1_i32, &t1_shape, 2, .int32);
    defer _ = mlx.mlx_array_free(t1_arr);
    var verify_input = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(verify_input);
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_vector_array_append_value(vec, t1_arr);
        _ = mlx.mlx_vector_array_append_value(vec, draft_ids);
        try mlx.check(mlx.mlx_concatenate_axis(&verify_input, vec, 1, s));
    }

    // Verify forward with layer captures — this round's verify IS the
    // next round's context producer.
    const cap_out = try allocator.alloc(mlx.mlx_array, model.config.target_layer_ids.len);
    defer {
        for (cap_out) |a| _ = mlx.mlx_array_free(a);
        allocator.free(cap_out);
    }
    for (cap_out) |*a| a.* = mlx.mlx_array_new();
    var cl = transformer_mod.CaptureLayers{ .ids = model.config.captureIds(), .out = cap_out };
    self.ctx.capture_layers = &cl;
    defer self.ctx.capture_layers = null;
    // Per-position SSM capture on a GDN trunk so partial accept can roll
    // back the recurrent state without re-forwarding (mirrors nextMtp).
    self.ctx.ple_defer = true;
    self.ctx.capture_ssm_seq = self.ctx.ssm_entries != null;
    var verify_logits = xfm.forwardWith(&self.ctx, verify_input) catch |e| {
        self.ctx.ple_defer = false;
        self.ctx.capture_ssm_seq = false;
        xfm.discardDeferredPle(&self.ctx);
        return e;
    };
    errdefer _ = mlx.mlx_array_free(verify_logits);
    self.ctx.ple_defer = false;
    self.ctx.capture_ssm_seq = false;
    if (!Transformer.deferredPleOnGpu(&self.ctx)) try xfm.flushDeferredPle(&self.ctx);
    defer if (self.ctx.ssm_entries) |entries| {
        for (entries) |*entry| transformer_mod.ssmFreeSpecCapture(entry);
    };
    self.dflash_attempted += 1;
    if (tracing) {
        // Captures ride the same forward — eval them here or their cost
        // is billed to `append`.
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_vector_array_append_value(vec, verify_logits);
        for (cap_out) |a| _ = mlx.mlx_vector_array_append_value(vec, a);
        try mlx.check(mlx.mlx_eval(vec));
        self.dflash_trace.add(.verify, ph.read());
        ph.reset();
    }

    // ── Phase 3: decide the longest accepted prefix ──
    var accept = try self.dflashAcceptGraph(allocator, .{
        .logits = verify_logits,
        .draft_ids = draft_ids,
        .draft_q = draft_q,
        .sel_path = sel_path,
        .m = m,
        .m_draft = m_draft,
        .serial = serial,
        .stochastic = stochastic,
    });
    defer accept.deinit();
    _ = mlx.mlx_array_free(verify_logits);
    verify_logits = .{ .ctx = null };

    // Append all 1+m verify captures into the assistant cache inside the verify
    // dispatch; partial accept trims the tail with an O(1) truncate (same path
    // under tracing).
    const pre_append = model.lilicorr == null and sel_path == null;
    const dctx_step_snap = dctx.cache.step;
    if (pre_append) {
        try dflash_mod.appendContext(model, dctx, cap_out, anchor_pos);
    }

    // One batched dispatch, then read (drafts branch + verify branch are
    // separate graphs — eval BOTH before reading either; the v26.5.6
    // 0%-acceptance class).
    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        _ = mlx.mlx_vector_array_append_value(eval_vec, draft_ids);
        if (pre_append) dctx.appendEvalArrays(eval_vec);
        accept.appendEvalArrays(eval_vec);
        try mlx.check(mlx.mlx_async_eval(eval_vec));
    }
    var drafts = try allocator.alloc(u32, m);
    errdefer allocator.free(drafts);
    if (sel_path) |sp| {
        @memcpy(drafts, sp.ids[0..m]);
    } else {
        try mlx.check(mlx.mlx_array_eval(draft_ids));
        const draft_data = mlx.mlx_array_data_int32(draft_ids) orelse return error.MlxArrayDataNull;
        for (drafts, 0..) |*d, idx| d.* = @intCast(draft_data[idx]);
    }
    if (Transformer.deferredPleOnGpu(&self.ctx)) {
        const verify_ids = try allocator.alloc(u32, 1 + m);
        defer allocator.free(verify_ids);
        verify_ids[0] = t1;
        @memcpy(verify_ids[1..], drafts[0..m]);
        try xfm.settleDeferredPle(&self.ctx, verify_ids);
    }
    const decision = try self.dflashDecide(&accept, t1, drafts, serial);
    const accepted = decision.accepted;

    if (tracing) {
        self.dflash_trace.add(.accept, ph.read());
        ph.reset();
    }

    // ── Phase 4: commit — truncate on partial accept, then grow the
    // assistant context by exactly the committed positions ──
    const n_commit: usize = 1 + @as(usize, accepted);
    if (accepted < m) {
        try self.ctx.cache.truncate(anchor_pos + n_commit, s);
        if (moe_path) {
            // Same bookkeeping as nextMtp's GDN arm: preserve the
            // pre-verify cache.step (prefix-cache kv_step contract),
            // roll every linear layer's recurrent state back to the
            // accepted position from the verify pass's capture, and
            // re-point moe_seq_offset at the committed length.
            self.ctx.cache.step = kv_step_snap;
            if (self.ctx.ssm_entries) |entries| {
                const gdn_captured = entries.len > 0 and entries[0].spec_state_seq.ctx != null;
                if (!gdn_captured) return error.SpecRollbackUnavailable;
                try self.rollbackSsmFromCapture(entries, accepted, 1 + m, s);
            }
            self.ctx.moe_seq_offset.* = anchor_pos + n_commit;
        } else if (hybrid_path) {
            if (self.ctx.ssm_entries) |entries| {
                // On a hybrid trunk only the CONV layers hold state, so
                // entry 0 may legitimately be an attention layer with no
                // capture at all — ask whether ANY layer recorded one.
                var captured = false;
                for (entries) |*e| {
                    if (e.spec_conv_input.ctx != null or e.spec_state_seq.ctx != null) {
                        captured = true;
                        break;
                    }
                }
                if (!captured) return error.SpecRollbackUnavailable;
                try self.rollbackSsmFromCapture(entries, accepted, bs, s);
            }
            self.ctx.moe_seq_offset.* = anchor_pos + n_commit;
        }
    }
    if (pre_append) {
        if (accepted < m) try dctx.cache.truncate(dctx_step_snap + n_commit, s);
        if (tracing) {
            self.dflash_trace.add(.append, ph.read());
            ph.reset();
        }
    } else {
        if (accepted == m) {
            try dflash_mod.appendContext(model, dctx, cap_out, anchor_pos);
        } else {
            const sliced = try allocator.alloc(mlx.mlx_array, cap_out.len);
            var sliced_n: usize = 0;
            defer {
                for (sliced[0..sliced_n]) |a| _ = mlx.mlx_array_free(a);
                allocator.free(sliced);
            }
            for (cap_out, sliced) |full, *out| {
                out.* = mlx.mlx_array_new();
                sliced_n += 1;
                const fsh = mlx.getShape(full);
                const start = [_]c_int{ 0, 0, 0 };
                const stop = [_]c_int{ 1, @intCast(n_commit), fsh[2] };
                const strides = [_]c_int{ 1, 1, 1 };
                try mlx.check(mlx.mlx_slice(out, full, &start, 3, &stop, 3, &strides, 3, s));
            }
            try dflash_mod.appendContext(model, dctx, sliced, anchor_pos);
        }
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        dctx.appendEvalArrays(eval_vec);
        if (tracing) {
            try mlx.check(mlx.mlx_eval(eval_vec));
            self.dflash_trace.add(.append, ph.read());
            ph.reset();
        } else {
            try mlx.check(mlx.mlx_async_eval(eval_vec));
        }
    }

    const tokens = try self.dflashCommitTokens(allocator, t1, drafts, decision);
    allocator.free(drafts);
    if (self.dflash_pol) |*pol| {
        dflashLazyObserve(pol, m, m_draft, accepted);
        if (sel_path) |sp| {
            for (sp.conf[0..m], 0..) |c, k| {
                if (k > accepted) break;
                pol.calib.observe(c, k < accepted);
            }
            if (log.enabled(.debug)) self.logDflashRound(sp.conf[0..m_draft], m, accepted);
        }
    }
    self.dflashRecordDrafted(n_commit, dflash_kv_watch.read());
    // The calibrated sticky gate stays as the bootstrap that gets serial
    // MEASURED (the chooser picks serial only from a measured w0 cell).
    self.checkDflashRuntimeGate();
    if (self.completion_tokens >= self.max_tokens) {
        self.done = true;
        self.finish_reason = "length";
    }

    if (tracing) {
        self.dflashTraceRoundEnd(accepted);
        self.dflash_gap_watch = io_util.Stopwatch.init(self.timer.io);
    }

    // Recall: the drafter's own realized yield sets the bar the record's
    // copies must beat; copy rounds feed their landing bands instead (observe).
    if (self.recall) |*rd| rd.noteHead(1 + @as(usize, accepted));

    return DrafterStepResult{
        .tokens = tokens,
        .accepted_tokens = accepted,
    };
}

/// Longest copied continuation a round verifies: the fused row kernels reach 16 rows.
pub const DFLASH_COPY_MAX: u32 = dflash_policy.MAX_DRAFTS;

/// Rows for a copy round whose draft came from the recall record: priced by
/// the record's own landing bands (the band its last proposal matched in),
/// against this request's measured plain cost. `pol.copy` is deliberately
/// untouched — that ladder stays trained by in-context copies alone.
fn recordRowsFor(ladder: dflash_policy.VerifyLadder, rd: *const recall_mod.Reader, avail: usize, plain_ms: f32) u32 {
    var p: [dflash_policy.MAX_DRAFTS]f32 = undefined;
    const n = @min(avail, p.len);
    @memset(p[0..n], @floatCast(rd.landingRate()));
    return dflash_policy.chooseRows(p[0..n], &dflash_policy.priorCostsFor(ladder, plain_ms)).rows;
}

/// A round whose drafts are the context's own continuation after `t1` (an echo, an edit, a repeated block):
/// no assistant forward, and as many rows as the cost ladder and the copies' record pay for.
pub fn dflashCopyRound(self: *Generator, allocator: std.mem.Allocator, t1: u32, anchor_pos: usize, kv_step_snap: usize, serial: bool, stochastic: bool, tracing: bool, ph: *io_util.Stopwatch, watch: io_util.Stopwatch) !?DrafterStepResult {
    const pol = &self.dflash_pol.?;
    // A whole-block target's assistant out-drafts a short match: it takes a copy only as a quoted span.
    const min_suffix = if (self.xfm.config.caps().dflash_whole_block) mtp_lookup.STRONG_SUFFIX else mtp_lookup.MIN_SUFFIX;
    const idx = try self.mtpLookupIndex(allocator);
    var found = idx.copyAfter(t1, DFLASH_COPY_MAX, min_suffix);
    var from_record = false;
    if (found == null or found.?.draft.len == 0 or found.?.suffix < min_suffix) {
        // Recall (sdk/recall): the persistent record's continuation when the
        // request's own context backs none — a regenerated reply or a re-sent
        // turn. Same round, same verify. The record is priced by its own
        // landing bands only (never `pol.copy`, which stays trained by
        // in-context copies alone), and the lookup keys off the trailing
        // window, never the whole history.
        if (self.recallArm()) |rd| {
            const committed = try allocator.alloc(u32, @min(self.prompt_ids_owned.len + self.generated_ids.items.len + 1, DFLASH_COPY_WINDOW));
            defer allocator.free(committed);
            pld_index.tailWindow(committed, self.prompt_ids_owned, self.generated_ids.items, t1);
            if (self.recallAsk(committed, DFLASH_COPY_MAX)) |copy| {
                found = .{ .draft = copy, .suffix = rd.last_match };
                from_record = true;
            }
        }
    }
    const f = found orelse return null;
    if (f.suffix < min_suffix or f.draft.len == 0) return null;
    const avail: usize = @min(f.draft.len, DFLASH_COPY_MAX, @as(usize, self.max_tokens -| self.completion_tokens -| 1));
    if (avail == 0) return null;
    const rows = pinnedRows(pol, avail) orelse if (from_record)
        recordRowsFor(pol.ladder, &self.recall.?, avail, pol.plain.ms)
    else
        dflash_policy.copyRowsForLadder(pol.ladder, &pol.copy, f.suffix, avail, pol.plain.ms);
    if (rows < 2) return null;
    const m: u32 = rows - 1;
    var ids: [dflash_policy.MAX_DRAFTS]i32 = undefined;
    for (f.draft[0..m], ids[0..m]) |t, *d| d.* = @intCast(t);
    const draft_ids = mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, @intCast(m) }, 2, .int32);
    defer _ = mlx.mlx_array_free(draft_ids);
    self.dflash_round_width = m;
    const suffix = f.suffix;
    const res = try self.dflashVerify(allocator, .{
        .t1 = t1,
        .m = m,
        .m_draft = m,
        .anchor_pos = anchor_pos,
        .kv_step_snap = kv_step_snap,
        .serial = serial,
        .stochastic = stochastic,
        .tracing = tracing,
        .ph = ph,
        .watch = watch,
        .draft_ids = draft_ids,
        .sel_path = null,
        .draft_q = .{ .ctx = null },
    });
    if (!from_record) pol.copy.observe(suffix, m, res.accepted_tokens);
    if (from_record) {
        if (self.recall) |*rd| rd.observe(@intCast(m), @intCast(res.accepted_tokens), self.recall_round);
        self.dflash_recalls += 1;
    }
    log.debug("  [dflash-copy] src={s} suffix={d} avail={d} drafts={d} accepted={d}\n", .{ @as([]const u8, if (from_record) "record" else "context"), suffix, avail, m, res.accepted_tokens });
    self.dflash_copies += 1;
    self.dflash_copy_drafted += m;
    self.dflash_copy_accepted += res.accepted_tokens;
    return res;
}

/// Parked captures per target layer before a plain stretch appends them anyway (a stretch the
/// policy's backoff allows is at most 32 rounds; this bounds the parked arrays whatever the caller does).
pub const DFLASH_PENDING_MAX: u32 = 32;

/// A plain DFlash round: t1 through the trunk alone, the verify forward at one row. Its captures
/// are parked in `dflash_pending` and join the assistant context with the next drafted round's append.
pub fn dflashPlainRound(self: *Generator, allocator: std.mem.Allocator, t1: u32, serial: bool, stochastic: bool, capture_mtp: bool) !DrafterStepResult {
    const xfm = self.xfm;
    const s = xfm.s;
    const model = self.dflash.?;
    self.dflash_round_width = 0;

    const t1_i32: i32 = @intCast(t1);
    const t1_arr = mlx.mlx_array_new_data(&t1_i32, &[_]c_int{ 1, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(t1_arr);
    const caps = try allocator.alloc(mlx.mlx_array, model.config.target_layer_ids.len);
    defer {
        for (caps) |a| _ = mlx.mlx_array_free(a);
        allocator.free(caps);
    }
    for (caps) |*a| a.* = mlx.mlx_array_new();
    var cl = transformer_mod.CaptureLayers{ .ids = model.config.captureIds(), .out = caps };
    self.ctx.capture_layers = &cl;
    self.ctx.capture_ssm_seq = false; // one row never rolls back
    var plain_streams: mlx.mlx_array = .{ .ctx = null };
    defer if (plain_streams.ctx != null) {
        _ = mlx.mlx_array_free(plain_streams);
    };
    var plain_last: mlx.mlx_array = .{ .ctx = null };
    defer if (plain_last.ctx != null) {
        _ = mlx.mlx_array_free(plain_last);
    };
    if (capture_mtp) {
        plain_streams = mlx.mlx_array_new();
        plain_last = mlx.mlx_array_new();
    }
    const forward = if (capture_mtp)
        xfm.forwardWithCaptureAll(&self.ctx, t1_arr, &plain_last, &plain_streams)
    else
        xfm.forwardWith(&self.ctx, t1_arr);
    self.ctx.capture_layers = null;
    const logits = try forward;
    defer _ = mlx.mlx_array_free(logits);

    // The captures are no dependency of the logits: evaluate them with the next token, or the
    // forward's streams stay alive behind them.
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    for (caps) |c| _ = mlx.mlx_vector_array_append_value(eval_vec, c);
    if (plain_streams.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, plain_streams);
    var picked: CommittedArgmax = .{};
    defer picked.deinit();
    const next_pending: u32 = blk: {
        if (stochastic) {
            const probs = try probsAtLastPos(logits, self.sampling, s);
            defer _ = mlx.mlx_array_free(probs);
            try mlx.check(mlx.mlx_async_eval(eval_vec));
            break :blk try sampleFromProbs(probs, self.correctionDraw(0), s);
        }
        picked = if (serial) try self.verifySerialSamples(logits, 1) else try verifyArgmax(logits, self.sampling.suppress_mask, s);
        _ = mlx.mlx_vector_array_append_value(eval_vec, picked.lazy());
        try mlx.check(mlx.mlx_async_eval(eval_vec));
        try mlx.check(mlx.mlx_array_eval(picked.lazy()));
        break :blk @intCast((try picked.ids(1))[0]);
    };
    if (serial) self.sampling.draw = self.generated_ids.items.len + 2;

    try self.dflashPark(allocator, caps, 1);
    if (capture_mtp and plain_streams.ctx != null) {
        // Seed `last_hidden` and an empty lazy `mtp_cache` anchored at `anchor_pos` (zero prefill cost).
        const moe_p = plugin_driver.positionsOf(xfm) == .gdn;
        const hyb_p = plugin_driver.positionsOf(xfm) == .hybrid;
        const anchor_pos: usize = (if (moe_p or hyb_p) self.ctx.moe_seq_offset.* else self.ctx.cache.step) - 1;
        if (self.has_last_hidden) _ = mlx.mlx_array_free(self.last_hidden);
        self.last_hidden = plain_streams;
        plain_streams = .{ .ctx = null };
        self.has_last_hidden = true;
        if (self.mtp_hist_stash) |*st| {
            st.deinit();
            self.mtp_hist_stash = null;
        }
        if (self.mtp_pre_draft) |*pd| {
            pd.deinit(allocator);
            self.mtp_pre_draft = null;
        }
        if (self.mtp_cache) |*mc| {
            try mc.truncate(0, s);
        } else {
            self.mtp_cache = try self.mtp.?.makeCache(allocator);
        }
        self.mtp_position_base = anchor_pos;
        self.dflash_mtp_stretch_rounds = 0;
        // Never charge the preceding DFlash / plain-seed rounds to the first MTP round's cost.
        self.mtp_regime_clock = null;
        self.spec_round_prev_width = null;
        self.spec_round_prev_width2 = null;
    }

    const tokens = try allocator.alloc(u32, 1);
    errdefer allocator.free(tokens);
    tokens[0] = t1;
    try self.generated_ids.append(allocator, t1);
    self.dflash_plain += 1;
    self.dflash_stats.record(0, 0);
    self.next_token_id = next_pending;
    self.advanceStep(1);
    if (self.completion_tokens >= self.max_tokens) {
        self.done = true;
        self.finish_reason = "length";
    }
    return DrafterStepResult{ .tokens = tokens, .accepted_tokens = 0 };
}

/// Park one forward's captures (and take them over: the caller's handles are left empty).
pub fn dflashPark(self: *Generator, allocator: std.mem.Allocator, caps: []mlx.mlx_array, rows: u32) !void {
    try self.dflash_pending.appendSlice(allocator, caps);
    for (caps) |*a| a.* = .{ .ctx = null };
    self.dflash_pending_rounds += 1;
    self.dflash_pending_rows += rows;
    if (self.dflash_pending_rounds >= DFLASH_PENDING_MAX) try self.dflashFlushPending(allocator);
}

/// Whether a plain tick can ride the serial pipeline (`next`'s fast path).
pub fn dflashCanPipeline(self: *const Generator) bool {
    return self.logprobs_n == 0 and !self.sampling.penalized() and self.sampling.constraint == null and self.step + 1 < self.max_tokens;
}

/// A plain tick on the serial pipeline: `next` overlaps the following forward with the host's work,
/// which a round of its own cannot. Its forwards carry the DFlash taps, parked like a plain round's.
pub fn dflashPlainPipelined(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    const model = self.dflash.?;
    const caps = try allocator.alloc(mlx.mlx_array, model.config.target_layer_ids.len);
    defer {
        for (caps) |a| _ = mlx.mlx_array_free(a);
        allocator.free(caps);
    }
    for (caps) |*a| a.* = mlx.mlx_array_new();
    var cl = transformer_mod.CaptureLayers{ .ids = model.config.captureIds(), .out = caps };
    self.ctx.capture_layers = &cl;
    defer self.ctx.capture_layers = null;
    self.ctx.capture_ssm_seq = false; // one row never rolls back
    // The stretch starts from the DFlash invariant (t1 not in the cache): forward it as `next`'s own bootstrap
    // would, here with the taps, so `next` finds the pipeline seeded and runs only its lookahead.
    if (!self.has_pending_logits and !self.has_pending_token) {
        const t1_i32: i32 = @intCast(self.next_token_id);
        const t1_arr = mlx.mlx_array_new_data(&t1_i32, &[_]c_int{ 1, 1 }, 2, .int32);
        defer _ = mlx.mlx_array_free(t1_arr);
        self.pending_logits = try self.xfm.forwardWith(&self.ctx, t1_arr);
        self.has_pending_logits = true;
        try self.dflashEvalPark(allocator, caps);
    }
    const tok = (try self.next(allocator)) orelse return null;
    // The lookahead's forward (none on the budget's last token) is already queued; its taps are small work behind it.
    if (caps[0].ctx != null) try self.dflashEvalPark(allocator, caps);
    const tokens = try allocator.alloc(u32, 1);
    tokens[0] = tok;
    self.dflash_plain += 1;
    self.dflash_stats.record(0, 0);
    // Consecutive pipelined ticks are the machine's plain period; the first of a stretch has no predecessor.
    const pol = &self.dflash_pol.?;
    if (pol.plain_watch) |*w| pol.plain.sample(@as(f32, @floatFromInt(w.read())) / @as(f32, std.time.ns_per_ms));
    pol.plain_watch = io_util.Stopwatch.init(self.timer.io);
    return DrafterStepResult{ .tokens = tokens, .accepted_tokens = 0 };
}

/// Evaluate a forward's taps (they are no dependency of its logits) and park them.
pub fn dflashEvalPark(self: *Generator, allocator: std.mem.Allocator, caps: []mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (caps) |c| _ = mlx.mlx_vector_array_append_value(vec, c);
    try mlx.check(mlx.mlx_async_eval(vec));
    try self.dflashPark(allocator, caps, 1);
    for (caps) |*a| a.* = mlx.mlx_array_new();
}

/// A drafted round after a pipelined stretch: land on the spec entry invariant, one token of the stretch emitted.
pub fn dflashLeavePipeline(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    switch (try self.drainPipelineForSpec(allocator)) {
        .drained => |tok| {
            const tokens = try allocator.alloc(u32, 1);
            tokens[0] = tok;
            self.dflash_unobserved = true;
            return DrafterStepResult{ .tokens = tokens, .accepted_tokens = 0 };
        },
        .stopped => return null,
        .already_clean, .stay_disabled => return error.PipelineHalfState,
    }
}

/// Append the plain rounds' parked captures to the assistant context as one block.
pub fn dflashFlushPending(self: *Generator, allocator: std.mem.Allocator) !void {
    const rounds = self.dflash_pending_rounds;
    if (rounds == 0) return;
    const model = self.dflash.?;
    const dctx = &self.dflash_ctx.?;
    const n_t = model.config.target_layer_ids.len;
    const merged = try allocator.alloc(mlx.mlx_array, n_t);
    defer {
        for (merged) |a| _ = mlx.mlx_array_free(a);
        allocator.free(merged);
    }
    for (merged) |*a| a.* = mlx.mlx_array_new();
    for (merged, 0..) |*out, t| {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (0..rounds) |r| _ = mlx.mlx_vector_array_append_value(vec, self.dflash_pending.items[r * n_t + t]);
        try mlx.check(mlx.mlx_concatenate_axis(out, vec, 1, self.xfm.s));
    }
    try dflash_mod.appendContext(model, dctx, merged, dctx.absLen());
    for (self.dflash_pending.items) |a| _ = mlx.mlx_array_free(a);
    self.dflash_pending.clearRetainingCapacity();
    self.dflash_pending_rounds = 0;
    self.dflash_pending_rows = 0;
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    dctx.appendEvalArrays(eval_vec);
    try mlx.check(mlx.mlx_async_eval(eval_vec));
}

/// The assistant context's length once the parked captures are counted: the trunk's cursor, always.
pub fn dflashContextLen(self: *const Generator) usize {
    return self.dflash_ctx.?.absLen() + self.dflash_pending_rows;
}

/// Bring the assistant context to the position `covers` (the committed prefix): parked captures appended, and a
/// pipelined lookahead's position dropped. A prefix-cache commit pairs the two only when they end together.
pub fn dflashSettle(self: *Generator, allocator: std.mem.Allocator, covers: usize) !void {
    const dctx = if (self.dflash_ctx) |*d| d else return;
    try self.dflashFlushPending(allocator);
    if (dctx.absLen() > covers and covers >= dctx.base_pos) try dctx.cache.truncate(covers - dctx.base_pos, self.xfm.s);
}

/// Back from the batched group after a `.company` yield (`specYieldTick` calls this once the slot
/// stops yielding): re-arm on a FRESH assistant window. Plain rounds never extended `dflash_ctx`,
/// so its pre-yield rows are stale by the overlap's length — a late-starting window at the live
/// position is self-consistent (sliding-window semantics, the same rule hot-prefix reuse leans on).
/// The first round back seeds it through `dflashPlainRound` via the empty-window gate, so the
/// re-arm costs one plain forward and recovers drafting as captures accumulate.
pub fn rearmDflashAfterCompany(self: *Generator, allocator: std.mem.Allocator) !void {
    std.debug.assert(self.spec_disabled_runtime and self.spec_disable_reason == .company);
    const model = self.dflash orelse return;
    // Parked captures cover positions behind the fresh window — drop them.
    for (self.dflash_pending.items) |a| _ = mlx.mlx_array_free(a);
    self.dflash_pending.clearRetainingCapacity();
    self.dflash_pending_rounds = 0;
    self.dflash_pending_rows = 0;
    const moe_path = self.xfm.moe_layers != null or plugin_driver.positionsOf(self.xfm) == .gdn;
    const hybrid_path = plugin_driver.positionsOf(self.xfm) == .hybrid;
    const anchor_pos: usize = if (moe_path or hybrid_path) self.ctx.moe_seq_offset.* else self.ctx.cache.step;
    var fresh = try dflash_mod.DflashCtx.init(allocator, model, anchor_pos);
    errdefer fresh.deinit();
    if (self.dflash_ctx) |*d| d.deinit();
    self.dflash_ctx = fresh;
    self.spec_disabled_runtime = false;
    self.spec_disable_reason = .none;
    log.info("  dflash=re-armed (company left; assistant window restarts at {d})\n", .{anchor_pos});
}

pub fn dflashMtpFallbackActive(self: *const Generator) bool {
    return self.dflash_pol != null and self.mtp != null and self.dflash != null and !self.dflash_mtp_retired and
        self.dflash.?.lilicorr == null and self.dflash.?.markov == null and
        mtp_mod.mtpCtxWithinLimit(generate_mod.max_mtp_ctx, self.mtpKvLen());
}

/// Transition cleanly from an MTP fallback stretch back to DFlash: discard any speculative
/// pre-draft and pending MTP history stash, and drop `last_hidden` so normal DFlash runs with
/// zero MTP capture overhead.
pub fn dflashDrainMtpToDflash(self: *Generator, allocator: std.mem.Allocator) !void {
    const s = self.xfm.s;
    if (self.mtp_pre_draft) |*pd| {
        const off0 = pd.off0;
        pd.deinit(allocator);
        self.mtp_pre_draft = null;
        if (self.mtp_cache) |*mc| {
            if (mc.step() > off0) try mc.truncate(off0, s);
        }
    }
    if (self.mtp_hist_stash) |*st| {
        const off0 = st.off0;
        st.deinit();
        self.mtp_hist_stash = null;
        if (self.mtp_cache) |*mc| {
            if (mc.step() > off0) try mc.truncate(off0, s);
        }
    }
    if (self.has_last_hidden) {
        _ = mlx.mlx_array_free(self.last_hidden);
        self.last_hidden = .{ .ctx = null };
        self.has_last_hidden = false;
    }
    self.mtp_regime_clock = null;
    self.spec_round_prev_width = null;
    self.spec_round_prev_width2 = null;
}

/// Tell the drafting backoff what a drafted round bought: the fallback rounds its tokens would
/// have cost, and what it took.
pub fn dflashRecordDrafted(self: *Generator, tokens: usize, wall_ns: u64) void {
    const pol = if (self.dflash_pol) |*p| p else return;
    const wall_ms = @as(f32, @floatFromInt(wall_ns)) / @as(f32, std.time.ns_per_ms);
    const tok: f32 = @floatFromInt(tokens);
    // Use the exact same plain-round exit as `origin/main` so DFlash never yields while it is
    // beating plain serial decode. Once an MTP fallback stretch has run on this request, compare
    // DFlash probes against MTP's measured ratio-of-EMAs `ms/tok`.
    const ref_ms: f32 = if (self.dflashMtpFallbackActive() and pol.mtp_tok > 0)
        pol.mtp_wall / pol.mtp_tok
    else
        self.dflashPlainMs();
    pol.drafting.recordAgainst(tok * ref_ms, wall_ms, ref_ms);
}

/// ms of a plain round for this request (policy rounds only).
pub fn dflashPlainMs(self: *const Generator) f32 {
    return self.dflash_pol.?.plain.ms;
}

/// Rows to verify (t1 included) for drafts with acceptance probabilities `p`: the pin, else the best tokens per ms.
pub fn dflashRowsFor(self: *const Generator, p: []const f32, costs: *const dflash_policy.Costs) u32 {
    const pol = &self.dflash_pol.?;
    return pinnedRows(pol, p.len) orelse dflash_policy.chooseRows(p, costs).rows;
}

/// The pinned row count (t1 included) for a round with `drafts` drafts, or null when the policy chooses.
fn pinnedRows(pol: *const DflashPol, drafts: usize) ?u32 {
    if (pol.pin_rows == 0) return null;
    return @min(pol.pin_rows, @as(u32, @intCast(drafts)) + 1);
}

/// Draft count `m` (`1..m_draft`) for a zero-sync lazy round, chosen from the request's
/// online acceptance EMA and verify ladder without a mid-round GPU sync.
pub fn dflashLazyPlanWidth(pol: *DflashPol, m_draft: u32, plain_ms: f32) u32 {
    if (pol.pin_rows > 0) return @max(@as(u32, 1), @min(pol.pin_rows, m_draft + 1) - 1);
    var p_acc: [dflash_policy.MAX_DRAFTS]f32 = undefined;
    pol.acc.fill(p_acc[0..m_draft]);
    var costs = dflash_policy.priorCostsFor(pol.ladder, plain_ms);
    const draft_sunk: f32 = if (pol.draft.ms > 0) pol.draft.ms else DFLASH_LAZY_DRAFT_SUNK_SHARE * plain_ms;
    for (1..costs.len) |r| costs[r] += draft_sunk;
    // Once drafting is committed for this round, verify at least one draft row (R >= 2).
    costs[1] = std.math.inf(f32);
    var chosen = dflash_policy.chooseRows(p_acc[0..m_draft], &costs).rows;
    if (pol.probe_m > 0) {
        chosen = @max(chosen, @min(pol.probe_m, m_draft) + 1);
        pol.probe_m = 0;
    }
    return @max(@as(u32, 1), chosen - 1);
}

/// Record a lazy round's outcome and arm a width probe after `DFLASH_PROBE_STREAK`
/// consecutive full-block accepts.
pub fn dflashLazyObserve(pol: *DflashPol, m: u32, m_draft: u32, accepted: u32) void {
    pol.acc.observe(m, accepted, accepted == m);
    if (accepted == m and m < m_draft) {
        pol.full_streak +|= 1;
        if (pol.full_streak >= DFLASH_PROBE_STREAK) {
            pol.probe_m = if (m >= DFLASH_WIDE_JUMP_MIN_M and pol.acc.overall() >= DFLASH_WIDE_JUMP_MIN_ACC)
                m_draft
            else
                @min(m_draft, m + 1);
        }
    } else {
        pol.full_streak = 0;
    }
}

/// Rows to verify (t1 included) for a draft whose per-position confidence the selector reports.
pub fn dflashPolicyRows(self: *Generator, sel: *const dflash_mod.SelectedPath, m_draft: u32) u32 {
    const pol = &self.dflash_pol.?;
    var p: [dflash_policy.MAX_DRAFTS]f32 = undefined;
    for (sel.conf[0..m_draft], p[0..m_draft]) |c, *out| out.* = pol.calib.probability(c);
    var costs = dflash_policy.priorCostsFor(pol.ladder, self.dflashPlainMs());
    // The assistant draft forward + head + selector is already paid on this round:
    // include the measured sunk draft time when choosing R so we maximize
    // E[tokens(R)] / (draft_ms + verify_ms(R)) instead of discarding usable drafts for R=1.
    const draft_sunk = pol.draft.ms;
    if (draft_sunk > 0) for (1..costs.len) |r| {
        costs[r] += draft_sunk;
    };
    return self.dflashRowsFor(p[0..m_draft], &costs);
}

/// `[dflash-round]`: what the selector was sure of against what the target kept (the calibration's raw material).
pub fn logDflashRound(self: *const Generator, conf: []const f32, rows_drafts: u32, accepted: u32) void {
    _ = self;
    var buf: [160]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    for (conf, 0..) |c, k| w.print("{s}{d:.2}", .{ if (k == 0) "" else "/", c }) catch break;
    log.debug("  [dflash-round] verified={d}/{d} accepted={d} conf={s}\n", .{ rows_drafts, conf.len, accepted, w.buffered() });
}

// ── tests ──

test "dflash sliding-window prefill skip matches full capture on first draft block" {
    if (mlx.noGpuBackend()) return;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var trunk_tmp = testing.tmpDir(.{});
    defer trunk_tmp.cleanup();
    var asst_tmp = testing.tmpDir(.{});
    defer asst_tmp.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_len = try trunk_tmp.dir.realPath(io, &trunk_buf);
    const trunk_path = trunk_buf[0..trunk_len];
    var asst_buf: [512]u8 = undefined;
    const asst_len = try asst_tmp.dir.realPath(io, &asst_buf);
    const asst_path = asst_buf[0..asst_len];
    try dflash_mod.TinyFix.writeTrunk(io, trunk_tmp.dir, trunk_path, s);
    try dflash_mod.TinyFix.writeAssistant(io, asst_tmp.dir, asst_path, s);
    var cfg = try model_mod.parseConfig(io, a, trunk_path);
    defer cfg.deinit(a);
    var xfm = try plugin_driver.load(io, a, &cfg, trunk_path, s);
    defer xfm.deinit();
    var dm = try dflash_mod.loadDflash(io, a, s, asst_path);
    defer dm.deinit();
    try dm.bind(&xfm);

    // Force every layer of the assistant to sliding_attention with window 6 (smaller than the 16-token prompt).
    for (dm.config.layer_types) |*lt| lt.* = .sliding_attention;
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 14, 2, 18, 25, 6, 11, 4, 21, 8 };
    var tok: Tokenizer = undefined;

    // 1) Sliding-window skip active (sliding_window = 6, prefill_chunk = 4 -> chunks 0..4 and 4..8 skipped, 8..12 sliced).
    var skip_toks: []const u32 = undefined;
    var skip_acc: u32 = 0;
    {
        dm.config.sliding_window = 6;
        var gen_skip = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, 8, .{ .temperature = 0 }, &.{}, .{
            .dflash_enabled = true,
            .dflash = &dm,
            .dflash_min_accepted_per_round = 0,
            .pinned_prefill_chunk = 4,
        });
        defer gen_skip.deinit(a);
        try testing.expectEqual(@as(usize, prompt.len), gen_skip.dflash_ctx.?.absLen());
        try testing.expect(gen_skip.dflash_ctx.?.base_pos > 0);
        const step_skip = (try gen_skip.nextDflash(a)).?;
        skip_toks = step_skip.tokens;
        skip_acc = step_skip.accepted_tokens;
    }
    defer a.free(skip_toks);

    // 2) Reference: full capture (window = 64 during prefill so nothing is skipped, then restore window = 6 before drafting).
    try xfm.resetCache();
    dm.config.sliding_window = 64;
    var gen_full = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, 8, .{ .temperature = 0 }, &.{}, .{
        .dflash_enabled = true,
        .dflash = &dm,
        .dflash_min_accepted_per_round = 0,
        .pinned_prefill_chunk = 4,
    });
    defer gen_full.deinit(a);
    try testing.expectEqual(@as(usize, 0), gen_full.dflash_ctx.?.base_pos);
    try testing.expectEqual(@as(usize, prompt.len), gen_full.dflash_ctx.?.absLen());
    try testing.expectEqual(@as(usize, prompt.len), gen_full.ctx.cache.step);
    dm.config.sliding_window = 6;
    const step_full = (try gen_full.nextDflash(a)).?;
    defer a.free(step_full.tokens);

    try testing.expectEqualSlices(u32, step_full.tokens, skip_toks);
    try testing.expectEqual(step_full.accepted_tokens, skip_acc);
}


test "lilicorr missing restored anchor takes a plain round and recovers it" {
    if (mlx.noGpuBackend()) return;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var trunk_tmp = testing.tmpDir(.{});
    defer trunk_tmp.cleanup();
    var asst_tmp = testing.tmpDir(.{});
    defer asst_tmp.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_len = try trunk_tmp.dir.realPath(io, &trunk_buf);
    const trunk_path = trunk_buf[0..trunk_len];
    var asst_buf: [512]u8 = undefined;
    const asst_len = try asst_tmp.dir.realPath(io, &asst_buf);
    const asst_path = asst_buf[0..asst_len];
    try dflash_mod.TinyFix.writeTrunk(io, trunk_tmp.dir, trunk_path, s);
    try dflash_mod.TinyFix.writeAssistant(io, asst_tmp.dir, asst_path, s);
    var cfg = try model_mod.parseConfig(io, a, trunk_path);
    defer cfg.deinit(a);
    var xfm = try plugin_driver.load(io, a, &cfg, trunk_path, mlx.gpuStream());
    defer xfm.deinit();
    var dm = try dflash_mod.loadDflash(io, a, s, asst_path);
    defer dm.deinit();
    try dm.bind(&xfm);
    var tok: Tokenizer = undefined;
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var gen = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, 8, .{ .temperature = 0 }, &.{}, .{
        .dflash_enabled = true,
        .dflash = &dm,
        .dflash_min_accepted_per_round = 0,
    });
    defer gen.deinit(a);
    // A restored context has its K/V but no LiLiCorr anchor row.
    try asst_tmp.dir.writeFile(io, .{ .sub_path = "fixture.safetensors", .data = @embedFile("../../../fixtures/lilicorr_fp32.safetensors") });
    const path = try std.fmt.allocPrint(a, "{s}/fixture.safetensors", .{asst_path});
    defer a.free(path);
    var fx = try model_mod.loadWeightsSingleFile(a, path);
    defer fx.deinit();
    dm.lilicorr = try lilicorr_mod.load(a, &fx, s, .{ .top_k = 3, .hidden = 8, .trunk = 12, .heads = 2, .slots = 3, .layers = 2, .factor = 6, .vector_eps = 0.0001, .logit_scale = 8, .rms_eps = 1e-6 });
    try testing.expect(gen.dflash_ctx.?.anchor.ctx == null);
    const pending = gen.next_token_id;
    const step = (try gen.nextDflash(a)).?;
    defer a.free(step.tokens);
    try testing.expectEqualSlices(u32, &[_]u32{pending}, step.tokens);
    try testing.expectEqual(@as(u32, 0), step.accepted_tokens);
    try testing.expectEqual(@as(u32, 1), gen.dflash_plain);
    try testing.expect(!gen.spec_disabled_runtime);
    try gen.dflashFlushPending(a);
    try testing.expect(gen.dflash_ctx.?.anchor.ctx != null);
    try testing.expectEqual(gen.ctx.cache.step, gen.dflash_ctx.?.absLen());
}

// Bar: a seeded sampled request repeats itself when the drafter's Markov head draws the drafts.
test "dflash: a seeded sampled request with a Markov-head drafter repeats itself" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_trunk = std.testing.tmpDir(.{});
    defer tmp_trunk.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_path = trunk_buf[0..try tmp_trunk.dir.realPath(io, &trunk_buf)];
    try dflash_mod.TinyFix.writeTrunk(io, tmp_trunk.dir, trunk_path, s);
    var tmp_asst = std.testing.tmpDir(.{});
    defer tmp_asst.cleanup();
    var asst_buf: [512]u8 = undefined;
    const asst_path = asst_buf[0..try tmp_asst.dir.realPath(io, &asst_buf)];
    try dflash_mod.TinyFix.writeMarkovAssistant(io, tmp_asst.dir, asst_path, s);

    var config = try model_mod.parseConfig(io, allocator, trunk_path);
    defer config.deinit(allocator);
    var tok_dummy: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28 };
    const want: usize = 24;

    var runs: [2][want]u32 = undefined;
    for (&runs) |*out| {
        var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream()); // the transformer owns its stream
        defer xfm.deinit();
        var dm = try dflash_mod.loadDflash(io, allocator, mlx.gpuStream(), asst_path);
        defer dm.deinit();
        try dm.bind(&xfm);
        // A trunk the row-exact kernels do not cover: its rounds draft by sampling instead of coupling to the draws.
        xfm.config.row_exact_covered = false;
        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, want, .{ .temperature = 1.0, .seed = 7 }, &.{}, .{
            .dflash_enabled = true,
            .dflash = &dm,
            .dflash_min_accepted_per_round = 0,
        });
        defer gen.deinit(allocator);
        try testing.expect(!gen.sampling.keyed);
        var n: usize = 0;
        while (n < want) {
            const res = (try gen.nextDflash(allocator)) orelse break;
            defer allocator.free(res.tokens);
            for (res.tokens) |t| {
                if (n < want) out[n] = t;
                n += 1;
            }
        }
        try testing.expect(n >= want);
        try testing.expect(gen.dflash_attempted > 0);
    }
    try testing.expectEqualSlices(u32, &runs[0], &runs[1]);
}

test "dflash: nextDflash greedy equals serial decode, invariants exact each round" {
    // Hermetic end-to-end round loop on the tiny llama trunk + tiny DFlash
    // assistant (dflash.TinyFix). The bar is the spec-decode contract:
    //   - greedy dflash-on emits EXACTLY the serial greedy tokens (any bug in
    //     verify alignment, rollback truncate, correction indexing, or the
    //     anchor-row drop shifts the stream);
    //   - after EVERY round: trunk cache.step == prompt_len + emitted and the
    //     assistant context tracks it exactly (base + step == cache.step) at
    //     whatever accepted counts the round produced.
    if (mlx.noGpuBackend()) return;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_trunk = std.testing.tmpDir(.{});
    defer tmp_trunk.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_len = try tmp_trunk.dir.realPath(io, &trunk_buf);
    const trunk_path = trunk_buf[0..trunk_len];
    try dflash_mod.TinyFix.writeTrunk(io, tmp_trunk.dir, trunk_path, s);

    var tmp_asst = std.testing.tmpDir(.{});
    defer tmp_asst.cleanup();
    var asst_buf: [512]u8 = undefined;
    const asst_len = try tmp_asst.dir.realPath(io, &asst_buf);
    const asst_path = asst_buf[0..asst_len];
    try dflash_mod.TinyFix.writeAssistant(io, tmp_asst.dir, asst_path, s);

    var config = try model_mod.parseConfig(io, allocator, trunk_path);
    defer config.deinit(allocator);

    var tok_dummy: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28 };
    const greedy = SamplingParams{ .temperature = 0.0 };
    const want: usize = 16;

    // Serial baseline.
    var serial: [want]u32 = undefined;
    {
        var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
        defer xfm.deinit();
        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, @intCast(want), greedy, &.{}, .{
            .skip_lazy_preforward = true,
        });
        defer gen.deinit(allocator);
        var n: usize = 0;
        while (n < want) {
            const t = (try gen.next(allocator)) orelse break;
            serial[n] = t;
            n += 1;
        }
        try testing.expectEqual(want, n);
    }

    // DFlash arm.
    {
        var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
        defer xfm.deinit();
        var dm = try dflash_mod.loadDflash(io, allocator, s, asst_path);
        defer dm.deinit();
        try dm.bind(&xfm);

        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, @intCast(want), greedy, &.{}, .{
            .dflash_enabled = true,
            .dflash = &dm,
            // This is the numeric DFlash guard, not the economics-gate test:
            // every emitted token must pass through nextDflash itself.
            .dflash_min_accepted_per_round = 0,
        });
        defer gen.deinit(allocator);
        try testing.expectEqual(@as(u32, 4), gen.dflash_block_size);
        // Prefill built context for the whole prompt.
        try testing.expectEqual(prompt.len, gen.dflash_ctx.?.absLen());
        try testing.expectEqual(prompt.len, gen.ctx.cache.step);

        var got = std.ArrayList(u32).empty;
        defer got.deinit(allocator);
        while (true) {
            const attempts_before = gen.dflash_attempted;
            // The budget's last token is the previous verify's: it leaves without a round.
            const last = gen.max_tokens -| gen.completion_tokens == 1;
            const res = (try gen.nextDflash(allocator)) orelse break;
            defer allocator.free(res.tokens);
            try got.appendSlice(allocator, res.tokens);
            // A real DFlash round commits trunk and assistant context to the
            // same exact boundary at every accepted count. Falling back here
            // would make the remaining equality checks compare serial decode
            // with itself and gut the default-on draft-quantization guard.
            try testing.expect(last or gen.dflash_attempted != attempts_before);
            try testing.expectEqual(prompt.len + gen.generated_ids.items.len - gen.unforwarded_tail, gen.ctx.cache.step);
            try testing.expectEqual(gen.ctx.cache.step, gen.dflash_ctx.?.absLen());
        }
        try testing.expect(gen.dflash_attempted > 0);
        try testing.expect(!gen.spec_disabled_runtime);
        try testing.expectEqual(want, got.items.len);
        try testing.expectEqual(@as(u32, @intCast(want)), gen.completion_tokens);
        try testing.expectEqual(want, gen.generated_ids.items.len);
        for (serial, got.items) |a, b| try testing.expectEqual(a, b);
    }

    // DFlash2 arm: selector-traced greedy drafts + dyn-conv forward. The bar
    // is unchanged — a selector draft only survives verify when it IS the
    // trunk argmax, so the emitted stream must still be byte-identical to
    // serial at every accepted count.
    {
        var tmp_a2 = std.testing.tmpDir(.{});
        defer tmp_a2.cleanup();
        var a2_buf: [512]u8 = undefined;
        const a2_path = a2_buf[0..try tmp_a2.dir.realPath(io, &a2_buf)];
        try dflash_mod.TinyFix.writeAssistant2(io, tmp_a2.dir, a2_path, s, false);

        var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
        defer xfm.deinit();
        var dm = try dflash_mod.loadDflash(io, allocator, s, a2_path);
        defer dm.deinit();
        try testing.expect(dm.selector != null);
        try dm.bind(&xfm);

        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, @intCast(want), greedy, &.{}, .{
            .dflash_enabled = true,
            .dflash = &dm,
            .dflash_min_accepted_per_round = 0,
        });
        defer gen.deinit(allocator);

        var got = std.ArrayList(u32).empty;
        defer got.deinit(allocator);
        while (true) {
            const attempts_before = gen.dflash_attempted;
            // The budget's last token is the previous verify's: it leaves without a round.
            const last = gen.max_tokens -| gen.completion_tokens == 1;
            const res = (try gen.nextDflash(allocator)) orelse break;
            defer allocator.free(res.tokens);
            try got.appendSlice(allocator, res.tokens);
            try testing.expect(last or gen.dflash_attempted != attempts_before);
            try testing.expectEqual(prompt.len + gen.generated_ids.items.len - gen.unforwarded_tail, gen.ctx.cache.step);
            try testing.expectEqual(gen.ctx.cache.step, gen.dflash_ctx.?.absLen());
        }
        try testing.expect(gen.dflash_attempted > 0);
        try testing.expectEqual(want, got.items.len);
        for (serial, got.items) |a, b| try testing.expectEqual(a, b);
    }
}

const PolicyArm = struct {
    /// A DFlash2 assistant (selector confidence) instead of the v1 block drafter.
    v2: bool,
    /// Verify exactly this many rows whenever the draft has them (0 = the policy chooses).
    pin_rows: u32 = 0,
    /// Pre-train the calibration to trust every draft, so the policy verifies the whole block.
    trust: bool = false,
    /// The target declares `Caps.dflash_whole_block`: the generator itself pins the rows to its block.
    whole_block: bool = false,
    sampled: bool = false,
    /// A prompt that ends mid-repeat, so the first round copies the context's continuation.
    copy: bool = false,
    /// With `copy`: the repeat is one pattern long, a match of 10 tokens, short of a quoted span.
    short: bool = false,
    record: bool = false,
};

/// Ten distinct ids repeated, then the first nine again: `COPY_PATTERN[9]` as t1 continues the repeat.
const COPY_PATTERN = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17 };
/// Twenty-four distinct ids above the fixture's usual range: no in-context
/// 4-gram can repeat inside it, and its last three ids occur nowhere earlier,
/// so the record graft's test round 1 can only draft from the RECORD.
const RECORD_PROMPT = [_]u32{ 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63 };
/// The fabricated t1 of the record-graft test: distinct from every prompt id.
const RECORD_T1: u32 = 70;

/// One request through `nextDflash` under the round policy on the tiny fixture pair, three plain
/// rounds first: the trunk and assistant cursors agree after EVERY round whatever mix of plain and
/// drafted rounds ran, and a greedy stream is the serial stream. Returns the generator's stats.
fn policyArm(arm: PolicyArm, serial: []const u32) !dflash_policy.PositionStats {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_trunk = std.testing.tmpDir(.{});
    defer tmp_trunk.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_path = trunk_buf[0..try tmp_trunk.dir.realPath(io, &trunk_buf)];
    try dflash_mod.TinyFix.writeTrunk(io, tmp_trunk.dir, trunk_path, s);
    var config = try model_mod.parseConfig(io, allocator, trunk_path);
    defer config.deinit(allocator);
    config.plugin.?.parsed.caps.dflash_whole_block = arm.whole_block;

    var tmp_asst = std.testing.tmpDir(.{});
    defer tmp_asst.cleanup();
    var asst_buf: [512]u8 = undefined;
    const asst_path = asst_buf[0..try tmp_asst.dir.realPath(io, &asst_buf)];
    if (arm.v2) try dflash_mod.TinyFix.writeAssistant2(io, tmp_asst.dir, asst_path, s, false) else try dflash_mod.TinyFix.writeAssistant(io, tmp_asst.dir, asst_path, s);

    var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
    defer xfm.deinit();
    var dm = try dflash_mod.loadDflash(io, allocator, s, asst_path);
    defer dm.deinit();
    try dm.bind(&xfm);

    var tok_dummy: Tokenizer = undefined; // never read by the Generator
    const copy_prompt = COPY_PATTERN ++ COPY_PATTERN ++ COPY_PATTERN[0..9].*;
    const short_prompt = COPY_PATTERN ++ COPY_PATTERN[0..9].*;
    const plain_prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28 };
    const prompt: []const u32 = if (arm.copy and arm.short) &short_prompt else if (arm.copy) &copy_prompt else if (arm.record) &RECORD_PROMPT else &plain_prompt;
    var copy_serial: [16]u32 = undefined;
    if (arm.copy) {
        var sx = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
        defer sx.deinit();
        var sg = try Generator.initWithOptions(io, allocator, &sx, &tok_dummy, prompt, 16, SamplingParams{ .temperature = 0.0 }, &.{}, .{ .skip_lazy_preforward = true });
        defer sg.deinit(allocator);
        sg.next_token_id = COPY_PATTERN[9];
        for (&copy_serial) |*t| t.* = (try sg.next(allocator)).?;
    }
    var record_serial: [16]u32 = undefined;
    var record_store: ?*recall_mod.Store = null;
    defer if (record_store) |*st| st.*.close();
    if (arm.record) {
        var sx = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
        defer sx.deinit();
        var sg = try Generator.initWithOptions(io, allocator, &sx, &tok_dummy, prompt, 16, SamplingParams{ .temperature = 0.0 }, &.{}, .{ .skip_lazy_preforward = true });
        defer sg.deinit(allocator);
        sg.next_token_id = RECORD_T1;
        for (&record_serial) |*t| t.* = (try sg.next(allocator)).?;
        // The record holds prompt + reply, exactly what finishRequest writes.
        var tmp_rec = std.testing.tmpDir(.{});
        var rec_buf: [512]u8 = undefined;
        const rec_root = rec_buf[0..try tmp_rec.dir.realPath(io, &rec_buf)];
        const rec_dir0 = try std.fmt.allocPrint(testing.allocator, "{s}/rec", .{rec_root});
        defer testing.allocator.free(rec_dir0);
        const rec_dir = try testing.allocator.dupeSentinel(u8, rec_dir0, 0);
        defer testing.allocator.free(rec_dir);
        var problem: []const u8 = "";
        defer if (problem.len > 0) testing.allocator.free(problem);
        record_store = (try recall_mod.Store.open(
            .{ .digest = @splat(5), .vocab = 100_000, .name = "dflash-record-fixture" },
            io,
            .{ .dir = rec_dir, .cap_bytes = 4 * 1024 * 1024, .read_only = false },
            &problem,
            testing.allocator,
        )) orelse return error.TestStoreOpen;
        record_store.?.readPrompt(prompt, 0);
        record_store.?.readReply(prompt, &record_serial);
        defer tmp_rec.cleanup();
    }
    const reference: []const u32 = if (arm.copy) &copy_serial else if (arm.record) &record_serial else serial;
    const sampling = if (arm.sampled) SamplingParams{ .temperature = 1.0, .seed = 7 } else SamplingParams{ .temperature = 0.0 };
    const want: u32 = 16;
    var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, prompt, want, sampling, &.{}, .{
        .dflash_enabled = true,
        .dflash = &dm,
        .dflash_policy = true,
    });
    defer gen.deinit(allocator);
    const pol = &gen.dflash_pol.?;
    if (arm.whole_block) try testing.expectEqual(gen.dflash_block_size, pol.pin_rows) else pol.pin_rows = arm.pin_rows;
    pol.drafting.owed = if (arm.copy or arm.record) 0 else 3;
    // The test IS a trusted peer: the record lane would otherwise keep the
    // grafts off (recall_loopback defaults false, as for keyed/LAN requests).
    if (arm.record) {
        gen.recall = .{ .st = record_store.? };
        gen.recall_loopback = true;
    }
    if (arm.copy) gen.next_token_id = COPY_PATTERN[9] else if (arm.record) gen.next_token_id = RECORD_T1;
    const plain_rounds: usize = if (arm.copy or arm.record) 0 else 3;
    if (arm.trust) for (0..10) |b| for (0..40) |_| pol.calib.observe((@as(f32, @floatFromInt(b)) + 0.5) / 10.0, true);

    var got = std.ArrayList(u32).empty;
    defer got.deinit(allocator);
    var round: usize = 0;
    while (true) : (round += 1) {
        const plain_before = gen.dflash_plain;
        const attempts_before = gen.dflash_attempted;
        const last = gen.max_tokens -| gen.completion_tokens == 1;
        const res = (try gen.nextDflash(allocator)) orelse break;
        defer allocator.free(res.tokens);
        try got.appendSlice(allocator, res.tokens);
        if (round < plain_rounds) {
            try testing.expectEqual(@as(usize, 1), res.tokens.len);
            try testing.expectEqual(plain_before + 1, gen.dflash_plain);
            try testing.expectEqual(attempts_before, gen.dflash_attempted);
        }
        // A plain stretch rides the serial pipeline: one lookahead token is in the trunk's cache, unemitted.
        const lookahead: usize = if (gen.has_pending_logits or gen.has_pending_token) 1 else 0;
        try testing.expectEqual(prompt.len + gen.generated_ids.items.len - gen.unforwarded_tail + lookahead, gen.ctx.cache.step);
        // The assistant context reaches the trunk's cursor, appended or still parked.
        try testing.expectEqual(gen.ctx.cache.step, gen.dflashContextLen());
        // A drafted round appends whatever the plain ones left parked.
        if (gen.dflash_attempted != attempts_before) try testing.expectEqual(gen.ctx.cache.step, gen.dflash_ctx.?.absLen());
        _ = last;
    }
    try testing.expect(gen.dflash_plain >= plain_rounds);
    // A whole-block target leaves a short match to its assistant.
    if (arm.copy) try testing.expectEqual(!(arm.short and arm.whole_block), gen.dflash_copies > 0);
    if (arm.record) {
        try testing.expect(gen.dflash_recalls > 0);
        try testing.expect(gen.dflash_copies >= gen.dflash_recalls);
    }
    try testing.expect(!gen.spec_disabled_runtime);
    try testing.expectEqual(@as(usize, want), got.items.len);
    try testing.expectEqual(want, gen.completion_tokens);
    if (!arm.sampled) for (reference, got.items) |a, b| try testing.expectEqual(a, b);
    // The scheduler settles the context to the committed prefix, whatever lookahead the run ended on.
    const committed = prompt.len + gen.generated_ids.items.len - gen.unforwarded_tail;
    try gen.dflashSettle(allocator, committed);
    try testing.expectEqual(committed, gen.dflash_ctx.?.absLen());
    return gen.dflash_stats;
}

test "dflash: the round policy runs plain rounds between drafted ones, the stream stays serial's" {
    // A plain round is the verify forward at one row (no assistant forward): it must advance the trunk
    // and the assistant context exactly like a drafted round, so DFlash can resume after any stretch of
    // them; a draft the policy verifies only in part must not shift the accept, rollback or q indexing.
    if (mlx.noGpuBackend()) return;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_trunk = std.testing.tmpDir(.{});
    defer tmp_trunk.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_path = trunk_buf[0..try tmp_trunk.dir.realPath(io, &trunk_buf)];
    try dflash_mod.TinyFix.writeTrunk(io, tmp_trunk.dir, trunk_path, s);
    var config = try model_mod.parseConfig(io, allocator, trunk_path);
    defer config.deinit(allocator);
    var tok_dummy: Tokenizer = undefined;
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28 };
    var serial: [16]u32 = undefined;
    {
        var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
        defer xfm.deinit();
        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, 16, SamplingParams{ .temperature = 0.0 }, &.{}, .{ .skip_lazy_preforward = true });
        defer gen.deinit(allocator);
        for (&serial) |*t| t.* = (try gen.next(allocator)).?;
    }

    // The v1 block drafter verifies its whole block (greedy and sampled).
    const v1 = try policyArm(.{ .v2 = false }, &serial);
    try testing.expect(v1.rows[4] > 0);
    const v1_sampled = try policyArm(.{ .v2 = false, .sampled = true }, &serial);
    try testing.expect(v1_sampled.rows[4] > 0);
    // The DFlash2 selector: two rows of a three-draft block, then the whole block once it is trusted.
    const two = try policyArm(.{ .v2 = true, .pin_rows = 2 }, &serial);
    try testing.expect(two.rows[2] > 0 and two.rows[3] == 0 and two.rows[4] == 0);
    const trusted = try policyArm(.{ .v2 = true, .trust = true }, &serial);
    try testing.expect(trusted.rows[4] > 0);
    // A target declaring `dflash_whole_block` pins its own rows to the block: no calibration needed.
    const whole = try policyArm(.{ .v2 = true, .whole_block = true }, &serial);
    try testing.expect(whole.rows[4] > 0);
    // A copied continuation (no assistant forward) is verified like any draft.
    _ = try policyArm(.{ .v2 = false, .copy = true }, &serial);
    _ = try policyArm(.{ .v2 = false, .copy = true, .sampled = true }, &serial);
    // A whole-block target takes a quoted span's copy, and leaves a 10-token match to its assistant.
    _ = try policyArm(.{ .v2 = false, .copy = true, .whole_block = true }, &serial);
    _ = try policyArm(.{ .v2 = false, .copy = true, .short = true }, &serial);
    _ = try policyArm(.{ .v2 = false, .copy = true, .short = true, .whole_block = true }, &serial);
    // The record graft: with no in-context continuation, the persistent
    // record's reply drafts the round and the output stays byte-identical.
    // pin_rows: the ladder prices copy rounds off measured plain-tick ms,
    // which a parallel-loaded shard can skew — the graft is what is under
    // test, not the ladder's timing, so the rows are pinned.
    _ = try policyArm(.{ .v2 = false, .record = true, .pin_rows = 8 }, &serial);
    // Sampled requests: the Leviathan accept reads q at the draft's own stride, whatever was kept.
    _ = try policyArm(.{ .v2 = true, .pin_rows = 2, .sampled = true }, &serial);
    _ = try policyArm(.{ .v2 = true, .trust = true, .sampled = true }, &serial);
}


test "dflash: lazy width planner probes wider on full-accept streak and jumps to m_draft on high acceptance" {
    var pol: DflashPol = .{};
    const m_draft: u32 = 7;
    const plain_ms: f32 = 17.7;

    // A single full accept does not arm a probe yet.
    dflashLazyObserve(&pol, 2, m_draft, 2);
    try testing.expectEqual(@as(u8, 1), pol.full_streak);
    try testing.expectEqual(@as(u32, 0), pol.probe_m);

    // Second consecutive full accept at m=2 (< DFLASH_WIDE_JUMP_MIN_M) steps up by +1.
    dflashLazyObserve(&pol, 2, m_draft, 2);
    try testing.expectEqual(@as(u8, 2), pol.full_streak);
    try testing.expectEqual(@as(u32, 3), pol.probe_m);
    const w_step = dflashLazyPlanWidth(&pol, m_draft, plain_ms);
    try testing.expect(w_step >= 3);
    try testing.expectEqual(@as(u32, 0), pol.probe_m); // probe consumed

    // Consecutive full accepts at m >= 3 with high overall EMA jump straight to m_draft.
    pol.full_streak = 0;
    dflashLazyObserve(&pol, 3, m_draft, 3);
    dflashLazyObserve(&pol, 3, m_draft, 3);
    try testing.expectEqual(m_draft, pol.probe_m);
    try testing.expectEqual(m_draft, dflashLazyPlanWidth(&pol, m_draft, plain_ms));

    // Any partial accept resets the streak and clears widening.
    dflashLazyObserve(&pol, 7, m_draft, 1);
    try testing.expectEqual(@as(u8, 0), pol.full_streak);
    try testing.expectEqual(@as(u32, 0), pol.probe_m);
}

test "dflash: pre-append plus truncate rollback leaves assistant cache bit-identical to sliced append" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir_path = dir_buf[0..dir_len];
    try dflash_mod.TinyFix.writeAssistant(io, tmp.dir, dir_path, s);

    var dm = try dflash_mod.loadDflash(io, allocator, s, dir_path);
    defer dm.deinit();

    var ctx_pre = try dflash_mod.DflashCtx.init(allocator, &dm, 0);
    defer ctx_pre.deinit();
    var ctx_ref = try dflash_mod.DflashCtx.init(allocator, &dm, 0);
    defer ctx_ref.deinit();

    const n_t = dm.config.target_layer_ids.len;
    const bs: c_int = 5;
    const n_commit: c_int = 2;
    const h: c_int = @intCast(dm.config.hidden_size);
    const caps = try allocator.alloc(mlx.mlx_array, n_t);
    defer {
        for (caps) |a| _ = mlx.mlx_array_free(a);
        allocator.free(caps);
    }
    const sliced = try allocator.alloc(mlx.mlx_array, n_t);
    defer {
        for (sliced) |a| _ = mlx.mlx_array_free(a);
        allocator.free(sliced);
    }
    const vals = try allocator.alloc(f32, @intCast(bs * h));
    defer allocator.free(vals);
    for (0..n_t) |ti| {
        for (vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i + ti * 7) % 19)) - 9)) * 0.1;
        const raw = mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ 1, bs, h }, 3, .float32);
        defer _ = mlx.mlx_array_free(raw);
        caps[ti] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&caps[ti], raw, .bfloat16, s));
        sliced[ti] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&sliced[ti], caps[ti], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, n_commit, h }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    }

    // Path A: pre-append all bs rows, eval, then O(1) truncate to n_commit.
    try dflash_mod.appendContext(&dm, &ctx_pre, caps, 0);
    {
        const ev = mlx.mlx_vector_array_new(); defer _ = mlx.mlx_vector_array_free(ev);
        ctx_pre.appendEvalArrays(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }
    try ctx_pre.cache.truncate(@intCast(n_commit), s);

    // Path B: reference sliced append of only n_commit rows.
    try dflash_mod.appendContext(&dm, &ctx_ref, sliced, 0);
    {
        const ev = mlx.mlx_vector_array_new(); defer _ = mlx.mlx_vector_array_free(ev);
        ctx_ref.appendEvalArrays(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }

    try testing.expectEqual(ctx_ref.absLen(), ctx_pre.absLen());
    // Forward the same block against both contexts and verify identical hidden states.
    const noise_ids = [_]i32{ 1, 2, 3, 4 };
    const noise_f = try allocator.alloc(f32, @intCast(noise_ids.len * @as(usize, @intCast(h))));
    defer allocator.free(noise_f);
    for (noise_f, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.1;
    const n_raw = mlx.mlx_array_new_data(noise_f.ptr, &[_]c_int{ 1, noise_ids.len, h }, 3, .float32);
    defer _ = mlx.mlx_array_free(n_raw);
    var noise = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(noise);
    try mlx.check(mlx.mlx_astype(&noise, n_raw, .bfloat16, s));

    const y_pre = try dflash_mod.forwardBlock(&dm, &ctx_pre, noise, @intCast(n_commit));
    defer _ = mlx.mlx_array_free(y_pre);
    const y_ref = try dflash_mod.forwardBlock(&dm, &ctx_ref, noise, @intCast(n_commit));
    defer _ = mlx.mlx_array_free(y_ref);
    var a32 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(a32);
    var b32 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(b32);
    try mlx.check(mlx.mlx_astype(&a32, y_pre, .float32, s));
    try mlx.check(mlx.mlx_astype(&b32, y_ref, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a32));
    try mlx.check(mlx.mlx_array_eval(b32));
    const n_el = mlx.mlx_array_size(a32);
    const ap = mlx.mlx_array_data_float32(a32).?[0..n_el];
    const bp = mlx.mlx_array_data_float32(b32).?[0..n_el];
    for (ap, bp) |av, bv| try testing.expectEqual(bv, av);
}

fn writeTinyMtpForTrunk(io: std.Io, dir: std.Io.Dir, dir_path: []const u8, s: mlx.mlx_stream) !void {
    _ = io;
    _ = dir;
    const TF = dflash_mod.TinyFix;
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    const q_out = TF.N_HEADS * TF.HEAD_DIM;
    const kv_out = TF.N_KV * TF.HEAD_DIM;
    try TF.putW(map, "mtp.fc.weight", TF.HIDDEN, 2 * TF.HIDDEN, 101, s);
    try TF.putNorm(map, "mtp.pre_fc_norm_embedding.weight", TF.HIDDEN, s);
    try TF.putNorm(map, "mtp.pre_fc_norm_hidden.weight", TF.HIDDEN, s);
    try TF.putNorm(map, "mtp.norm.weight", TF.HIDDEN, s);
    try TF.putNorm(map, "mtp.layers.0.input_layernorm.weight", TF.HIDDEN, s);
    try TF.putNorm(map, "mtp.layers.0.post_attention_layernorm.weight", TF.HIDDEN, s);
    try TF.putNorm(map, "mtp.layers.0.self_attn.q_norm.weight", TF.HEAD_DIM, s);
    try TF.putNorm(map, "mtp.layers.0.self_attn.k_norm.weight", TF.HEAD_DIM, s);
    try TF.putW(map, "mtp.layers.0.self_attn.q_proj.weight", 2 * q_out, TF.HIDDEN, 102, s);
    try TF.putW(map, "mtp.layers.0.self_attn.k_proj.weight", kv_out, TF.HIDDEN, 103, s);
    try TF.putW(map, "mtp.layers.0.self_attn.v_proj.weight", kv_out, TF.HIDDEN, 104, s);
    try TF.putW(map, "mtp.layers.0.self_attn.o_proj.weight", TF.HIDDEN, q_out, 105, s);
    try TF.putW(map, "mtp.layers.0.mlp.gate_proj.weight", TF.INTER, TF.HIDDEN, 106, s);
    try TF.putW(map, "mtp.layers.0.mlp.up_proj.weight", TF.INTER, TF.HIDDEN, 107, s);
    try TF.putW(map, "mtp.layers.0.mlp.down_proj.weight", TF.HIDDEN, TF.INTER, 108, s);
    const path = try std.fs.path.joinZ(testing.allocator, &.{ dir_path, "model-mtp.safetensors" });
    defer testing.allocator.free(path);
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try mlx.check(mlx.mlx_save_safetensors(path.ptr, map, meta));
}

test "dflash: lazy MTP fallback inside DFlashPol preserves both cache cursors and serial greedy output" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_trunk = testing.tmpDir(.{});
    defer tmp_trunk.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_path = trunk_buf[0..try tmp_trunk.dir.realPath(io, &trunk_buf)];
    try dflash_mod.TinyFix.writeTrunk(io, tmp_trunk.dir, trunk_path, s);

    var tmp_asst = testing.tmpDir(.{});
    defer tmp_asst.cleanup();
    var asst_buf: [512]u8 = undefined;
    const asst_path = asst_buf[0..try tmp_asst.dir.realPath(io, &asst_buf)];
    try dflash_mod.TinyFix.writeAssistant(io, tmp_asst.dir, asst_path, s);

    var tmp_mtp = testing.tmpDir(.{});
    defer tmp_mtp.cleanup();
    var mtp_buf: [512]u8 = undefined;
    const mtp_path = mtp_buf[0..try tmp_mtp.dir.realPath(io, &mtp_buf)];
    try writeTinyMtpForTrunk(io, tmp_mtp.dir, mtp_path, s);

    var config = try model_mod.parseConfig(io, allocator, trunk_path);
    defer config.deinit(allocator);

    var tok_dummy: Tokenizer = undefined;
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22 };
    const greedy = SamplingParams{ .temperature = 0.0 };
    const want: usize = 16;

    // Serial greedy baseline (each `load` owns and frees its stream handle on `deinit`).
    var serial: [want]u32 = undefined;
    {
        var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
        defer xfm.deinit();
        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, @intCast(want), greedy, &.{}, .{
            .skip_lazy_preforward = true,
        });
        defer gen.deinit(allocator);
        var n: usize = 0;
        while (n < want) : (n += 1) serial[n] = (try gen.next(allocator)).?;
    }

    // Co-resident DFlash + lazy MTP fallback: zero MTP prefill (mtp_cache == null at init),
    // DFlash rounds -> Drafting exit (1 plain seed + MTP rounds) -> Drafting probe back to DFlash.
    var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
    defer xfm.deinit();
    var dm = try dflash_mod.loadDflash(io, allocator, mlx.gpuStream(), asst_path);
    defer dm.deinit();
    try dm.bind(&xfm);
    var mm = try mtp_mod.loadMtp(io, allocator, mlx.gpuStream(), mtp_path);
    defer mm.deinit();
    xfm.config.attn_output_gate = true;
    try mm.bind(&xfm);
    xfm.config.attn_output_gate = false;

    var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, @intCast(want), greedy, &.{}, .{
        .dflash_enabled = true,
        .dflash = &dm,
        .dflash_policy = true,
        .dflash_min_accepted_per_round = 0,
        .mtp_enabled = false,
        .mtp = .{ .qwen = &mm },
    });
    defer gen.deinit(allocator);
    // Zero-overhead prefill invariant: no MTP cache or last_hidden created until fallback triggers.
    try testing.expect(gen.mtp_cache == null);
    try testing.expect(!gen.has_last_hidden);

    var got: [want]u32 = undefined;
    var emitted: usize = 0;
    var round: usize = 0;
    while (emitted < want) : (round += 1) {
        const pol = &gen.dflash_pol.?;
        // Script transitions via Drafting.owed: round 0..1 DFlash -> round 2 plain seed ->
        // round 3..4 MTP -> round 5+ DFlash probe.
        if (round == 0 or round == 1) {
            pol.drafting.owed = 0;
        } else if (round == 2) {
            pol.drafting.owed = 8; // >= 8 rounds arms MTP: 1 plain seed + 2 MTP rounds before probe at round 5
        } else if (round >= 5) {
            pol.drafting.owed = 0;
        }
        const res = (try gen.nextDflash(allocator)) orelse break;
        defer allocator.free(res.tokens);
        for (res.tokens) |t| {
            got[emitted] = t;
            emitted += 1;
        }
        const trunk_pos = gen.ctx.cache.step;
        if (emitted < want) {
            try testing.expectEqual(prompt.len + emitted, trunk_pos);
            try testing.expectEqual(trunk_pos, gen.dflashContextLen());
            if (round <= 1) {
                // Normal DFlash rounds incur zero MTP capture overhead.
                try testing.expect(gen.mtp_cache == null and !gen.has_last_hidden);
            } else if (round == 2) {
                // Plain seed initialized lazy empty mtp_cache anchored at trunk_pos - 1.
                try testing.expect(gen.mtp_cache != null and gen.has_last_hidden);
                try testing.expectEqual(trunk_pos - 1, gen.mtp_position_base + gen.mtpCommittedHistoryLen());
            } else if (round == 3 or round == 4) {
                // MTP rounds keep both cursors aligned and preserve spec_round_prev_width.
                const mtp_stash_n: usize = if (gen.mtp_hist_stash) |st| st.n else 0;
                try testing.expectEqual(trunk_pos - 1, gen.mtp_position_base + gen.mtpCommittedHistoryLen() + mtp_stash_n);
                try testing.expect(gen.spec_round_prev_width != null and gen.spec_round_prev_width.? > 0);
            } else if (round == 5) {
                // Returning to DFlash dropped last_hidden so DFlash resumes with zero MTP overhead.
                try testing.expect(!gen.has_last_hidden);
            }
        }
    }
    try testing.expectEqual(want, emitted);
    try testing.expect(gen.dflash_attempted >= 3 and gen.dflash_plain >= 1 and gen.dflash_mtp_rounds >= 2);
    try testing.expectEqualSlices(u32, &serial, &got);
}

fn hostF32(a: std.mem.Allocator, x: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, x, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    return a.dupe(f32, mlx.mlx_array_data_float32(f).?[0..mlx.mlx_array_size(f)]);
}

test "forced span: an M-RoPE MTP head takes the window's forwards into its history and a draft model its last row, as a prefill builds them" {
    // Bar: after the window and its release drain, spec is on and the drafter drafts as one prefilled over the reply.
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_trunk = testing.tmpDir(.{});
    defer tmp_trunk.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_path = trunk_buf[0..try tmp_trunk.dir.realPath(io, &trunk_buf)];
    try dflash_mod.TinyFix.writeTrunk(io, tmp_trunk.dir, trunk_path, s);
    var tmp_mtp = testing.tmpDir(.{});
    defer tmp_mtp.cleanup();
    var mtp_buf: [512]u8 = undefined;
    const mtp_path = mtp_buf[0..try tmp_mtp.dir.realPath(io, &mtp_buf)];
    try writeTinyMtpForTrunk(io, tmp_mtp.dir, mtp_path, s);
    var config = try model_mod.parseConfig(io, allocator, trunk_path);
    defer config.deinit(allocator);
    var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
    defer xfm.deinit();
    var mm = try mtp_mod.loadMtp(io, allocator, mlx.gpuStream(), mtp_path);
    defer mm.deinit();
    xfm.config.attn_output_gate = true;
    try mm.bind(&xfm);
    xfm.config.attn_output_gate = false;

    var tok_dummy: Tokenizer = undefined;
    const greedy = SamplingParams{ .temperature = 0.0 };
    const opts: Generator.InitOptions = .{ .mtp_enabled = true, .mtp = .{ .qwen = &mm }, .model_has_mtp = true };
    const Probe = struct {
        /// The head's draft logits for `next` beside `last_hidden`, on the host.
        fn draft(a: std.mem.Allocator, gen: *Generator, next: u32) ![]f32 {
            const id: i32 = @intCast(next);
            const id_arr = mlx.mlx_array_new_data(&id, &[_]c_int{1}, 1, .int32);
            defer _ = mlx.mlx_array_free(id_arr);
            const out = try gen.mtp.?.forward(gen.xfm, &gen.mtp_cache.?, id_arr, gen.last_hidden, @intCast(gen.mtp_cache.?.step()), .logits, null, null);
            defer if (out.hidden_next.ctx != null) {
                _ = mlx.mlx_array_free(out.hidden_next);
            };
            defer _ = mlx.mlx_array_free(out.logits);
            return hostF32(a, out.logits, gen.xfm.s);
        }
        /// The head's history keys (its first layer), on the host.
        fn keys(a: std.mem.Allocator, gen: *Generator) ![]f32 {
            return hostF32(a, gen.mtp_cache.?.kv().?.entries[0].key_view, gen.xfm.s);
        }
    };

    // The window's flow: seed the pending row, one forced token per tick, the release drain.
    const mrope_table = [_]i32{ 0, 0, 0 };
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22 };
    const forced = [_]u32{ 17, 4 };
    var reply: std.ArrayList(u32) = .empty;
    defer reply.deinit(allocator);
    var next: u32 = 0;
    var hist: usize = 0;
    const got = blk: {
        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, 16, greedy, &.{}, opts);
        defer gen.deinit(allocator);
        // A text request's head re-seeds instead; an M-RoPE one cannot. Past its one-row table the head ropes as text.
        try testing.expect(!gen.mtpSpanJoinsHistory());
        gen.ctx.mrope_pos = &mrope_table;
        gen.ctx.mrope_total = 1;
        gen.ctx.mrope_delta = 0;
        defer gen.ctx.mrope_pos = null;
        try testing.expect(gen.mtpSpanJoinsHistory());
        try testing.expect(try gen.seedPendingLogits(allocator));
        for (forced) |f| {
            const r = try gen.commitForcedTokens(allocator, &.{f});
            defer allocator.free(r.emitted);
            try testing.expect(r.synced);
            try reply.appendSlice(allocator, r.emitted);
        }
        switch (try gen.drainPipelineForSpec(allocator)) {
            .drained => |t| try reply.append(allocator, t),
            else => return error.TestUnexpectedResult,
        }
        try testing.expect(!gen.spec_disabled_runtime and gen.mtp_serial_exit == .none);
        next = gen.next_token_id;
        hist = gen.mtpCommittedHistoryLen();
        break :blk try Probe.draft(allocator, &gen, next);
    };
    defer allocator.free(got);
    try testing.expectEqualSlices(u32, &forced, reply.items[1..]);

    // `commitForcedTick`'s flow from the spec exit: the pending token and every forced one in one span.
    var span_keys: []f32 = &.{};
    defer allocator.free(span_keys);
    const got_span = blk: {
        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, 16, greedy, &.{}, opts);
        defer gen.deinit(allocator);
        gen.ctx.mrope_pos = &mrope_table;
        gen.ctx.mrope_total = 1;
        gen.ctx.mrope_delta = 0;
        defer gen.ctx.mrope_pos = null;
        const r = try gen.commitForcedTokens(allocator, &forced);
        defer allocator.free(r.emitted);
        try testing.expect(r.synced);
        try testing.expectEqualSlices(u32, reply.items[0..2], r.emitted);
        try testing.expect(try gen.drainPipelineForSpec(allocator) == .drained);
        try testing.expectEqual(next, gen.next_token_id);
        try testing.expectEqual(hist, gen.mtpCommittedHistoryLen());
        span_keys = try Probe.keys(allocator, &gen);
        break :blk try Probe.draft(allocator, &gen, next);
    };
    defer allocator.free(got_span);

    // A draft model reads only the last row's hidden: the same flow on a plain generator with one bound.
    const Model = std.meta.Child(std.meta.Child(@TypeOf(@as(Generator, undefined).drafter)));
    const dm = try allocator.create(Model);
    defer allocator.destroy(dm);
    const seeded = blk: {
        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, 16, greedy, &.{}, .{ .skip_lazy_preforward = true });
        defer gen.deinit(allocator);
        gen.drafter = dm;
        defer gen.drafter = null;
        gen.last_hidden = mlx.mlx_array_new();
        gen.has_last_hidden = true;
        try testing.expect(try gen.seedPendingLogits(allocator));
        for (forced) |f| {
            const r = try gen.commitForcedTokens(allocator, &.{f});
            defer allocator.free(r.emitted);
            try testing.expect(r.synced);
        }
        try testing.expect(try gen.drainPipelineForSpec(allocator) == .drained);
        try testing.expectEqual(next, gen.next_token_id);
        break :blk try hostF32(allocator, gen.last_hidden, s);
    };
    defer allocator.free(seeded);

    // The same tokens as a prompt.
    const whole = try std.mem.concat(allocator, u32, &.{ &prompt, reply.items });
    defer allocator.free(whole);
    var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, whole, 16, greedy, &.{}, opts);
    defer gen.deinit(allocator);
    try testing.expectEqual(gen.next_token_id, next);
    try testing.expectEqual(gen.mtpCommittedHistoryLen(), hist);
    const row = try hostF32(allocator, gen.last_hidden, s);
    defer allocator.free(row);
    try testing.expectEqual(row.len, seeded.len);
    // Within bf16 drift of the prefill's last row; any other row misses by far more.
    for (row, seeded) |w, g| try testing.expectApproxEqAbs(w, g, 0.4);
    const want = try Probe.draft(allocator, &gen, next);
    defer allocator.free(want);
    const want_keys = try Probe.keys(allocator, &gen);
    defer allocator.free(want_keys);
    // [1, heads, rows, dim]. The span's rows, each paired with the hidden before it, match the prefill's; a row paired
    // with its own hidden misses by far more.
    const shape = mlx.getShape(gen.mtp_cache.?.kv().?.entries[0].key_view);
    const heads: usize = @intCast(shape[1]);
    const dim: usize = @intCast(shape[3]);
    const rows = span_keys.len / (heads * dim);
    try testing.expect(rows > prompt.len);
    for (0..heads) |hd| for (prompt.len - 1..rows) |r| for (0..dim) |i| {
        try testing.expectApproxEqAbs(want_keys[hd * (want_keys.len / heads) + r * dim + i], span_keys[hd * rows * dim + r * dim + i], 0.3);
    };
    try testing.expectEqual(want.len, got.len);
    // Within bf16 drift of the prefilled head; a history with the window's hole misses by far more.
    for (want, got, got_span) |w, g, g2| {
        try testing.expectApproxEqAbs(w, g, 0.15);
        try testing.expectApproxEqAbs(w, g2, 0.15);
    }
}

test "dflash: a standby MTP round that trips the head's acceptance gate retires the head, and DFlash keeps probing" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_trunk = testing.tmpDir(.{});
    defer tmp_trunk.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_path = trunk_buf[0..try tmp_trunk.dir.realPath(io, &trunk_buf)];
    try dflash_mod.TinyFix.writeTrunk(io, tmp_trunk.dir, trunk_path, s);

    var tmp_asst = testing.tmpDir(.{});
    defer tmp_asst.cleanup();
    var asst_buf: [512]u8 = undefined;
    const asst_path = asst_buf[0..try tmp_asst.dir.realPath(io, &asst_buf)];
    try dflash_mod.TinyFix.writeAssistant(io, tmp_asst.dir, asst_path, s);

    var tmp_mtp = testing.tmpDir(.{});
    defer tmp_mtp.cleanup();
    var mtp_buf: [512]u8 = undefined;
    const mtp_path = mtp_buf[0..try tmp_mtp.dir.realPath(io, &mtp_buf)];
    try writeTinyMtpForTrunk(io, tmp_mtp.dir, mtp_path, s);

    var config = try model_mod.parseConfig(io, allocator, trunk_path);
    defer config.deinit(allocator);

    var tok_dummy: Tokenizer = undefined;
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22 };
    const greedy = SamplingParams{ .temperature = 0.0 };
    const want: usize = 24;

    var serial: [want]u32 = undefined;
    {
        var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
        defer xfm.deinit();
        var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, @intCast(want), greedy, &.{}, .{
            .skip_lazy_preforward = true,
        });
        defer gen.deinit(allocator);
        var n: usize = 0;
        while (n < want) : (n += 1) serial[n] = (try gen.next(allocator)).?;
    }

    var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
    defer xfm.deinit();
    var dm = try dflash_mod.loadDflash(io, allocator, mlx.gpuStream(), asst_path);
    defer dm.deinit();
    try dm.bind(&xfm);
    var mm = try mtp_mod.loadMtp(io, allocator, mlx.gpuStream(), mtp_path);
    defer mm.deinit();
    xfm.config.attn_output_gate = true;
    try mm.bind(&xfm);
    xfm.config.attn_output_gate = false;

    var gen = try Generator.initWithOptions(io, allocator, &xfm, &tok_dummy, &prompt, @intCast(want), greedy, &.{}, .{
        .dflash_enabled = true,
        .dflash = &dm,
        .dflash_policy = true,
        .dflash_min_accepted_per_round = 0,
        .mtp_enabled = false,
        .mtp = .{ .qwen = &mm },
        .mtp_depth = 1,
    });
    defer gen.deinit(allocator);

    var got: [want]u32 = undefined;
    var emitted: usize = 0;
    var round: usize = 0;
    var attempted_at_trip: u64 = 0;
    while (emitted < want) : (round += 1) {
        const pol = &gen.dflash_pol.?;
        // Round 0 DFlash -> round 1 plain seed -> round 2 MTP, whose head enters it past warmup with a
        // depth-one window one round short of full and no accepted first draft, so the round trips the
        // acceptance gate -> round 3 DFlash probe -> round 4..5 a fallback stretch that would arm MTP
        // again -> round 6+ DFlash.
        if (round == 0 or round == 3 or round >= 6) {
            pol.drafting.owed = 0;
        } else if (round == 1 or round == 4) {
            pol.drafting.owed = 8;
        } else if (round == 2) {
            gen.mtp_ev_rounds = Generator.MTP_EV_WARMUP_ROUNDS;
            gen.mtp_window_idx = Generator.MTP_DEPTH_WINDOW - 1;
            gen.mtp_window_accepted = @splat(0);
        }
        const res = (try gen.nextDflash(allocator)) orelse break;
        defer allocator.free(res.tokens);
        for (res.tokens) |t| {
            got[emitted] = t;
            emitted += 1;
        }
        if (round == 2) {
            try testing.expectEqual(@as(u64, 1), gen.dflash_mtp_rounds);
            attempted_at_trip = gen.dflash_attempted;
        }
    }
    try testing.expectEqual(want, emitted);
    try testing.expect(round > 6);
    try testing.expect(!gen.spec_disabled_runtime);
    try testing.expect(gen.dflash_attempted > attempted_at_trip);
    try testing.expectEqual(@as(u64, 1), gen.dflash_mtp_rounds);
    try testing.expectEqualSlices(u32, &serial, &got);
}
