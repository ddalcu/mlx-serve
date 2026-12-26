//! Zero-sync GPU-lazy static-width Tree-MTP for `spec_tree`-capable plugin MTP heads on Metal.
//! Drafts a fixed asymmetric tree (`w = 4..10`, opt-in via `MLX_SERVE_MTP_TREE`, default off)
//! in a single lazy graph, verifies all nodes in one trunk forward, and commits the accepted path.

const std = @import("std");
const abi = @import("../../../../abi/plugin.zig");
const env = @import("../../../../env.zig");
const io_util = @import("../../../../sdk/util/io_util.zig");
const mlx = @import("../../../../mlx/ffi.zig");
const mtp_mod = @import("../../../../sdk/spec/mtp/mtp.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const generate_mod = @import("../../generate.zig");
const plugin_head = @import("../../plugin/head.zig");
const transformer_mod = @import("../../transformer.zig");
const DrafterStepResult = @import("../drafter.zig").DrafterStepResult;
const DFLASH_TREE_W = @import("../dflash_tree.zig").DFLASH_TREE_W;
const VERIFY_PIPELINE_LAYERS = @import("../dflash_tree.zig").VERIFY_PIPELINE_LAYERS;
const Generator = @import("../../generate/generator.zig").Generator;
const PluginRef = @import("../mtp_head_ref.zig").MtpCacheRef.PluginRef;
const applySuppressMask = @import("../../sampling/params.zig").applySuppressMask;
const capAcceptedForTokenBudget = @import("../verify.zig").capAcceptedForTokenBudget;
const isEosId = @import("../../../../sdk/request/stops.zig").isEosId;
const mtpEmaMs = @import("regime.zig").mtpEmaMs;
const mtpPinnedDepth = @import("regime.zig").mtpPinnedDepth;
const mtpRoundOff0 = @import("chain.zig").mtpRoundOff0;
const probsAllPositions = @import("../../sampling/spec_sampling.zig").probsAllPositions;
const seedKey = @import("../../sampling/lazy.zig").seedKey;
const specDecodeUnsupported = @import("../verify.zig").specDecodeUnsupported;
const specTreeFor = @import("../tree.zig").specTreeFor;
const ssmHasSpecCapture = @import("../../ssm/entry.zig").ssmHasSpecCapture;
const verifyArgmax = @import("../verify.zig").verifyArgmax;
const walkTree = @import("../dflash_tree.zig").walkTree;

const Array = mlx.mlx_array;
const Transformer = transformer_mod.Transformer;

pub const MAX_W: usize = DFLASH_TREE_W;
pub const MIN_TREE_MTP_W: usize = 4;
pub const DEFAULT_TREE_MTP_W: usize = 4;
pub const MAX_TREE_MTP_W: usize = 10;

/// Test override: `null` reads `MLX_SERVE_MTP_TREE`, `0` forces off, `1..` forces that clamped static width.
pub var width_override: ?usize = null;

pub const Topology = struct {
    w: usize,
    parents: [MAX_W]i32,
    depth: [MAX_W]i32,
    max_depth: i32,
    has_c2: bool,
    has_g01: bool,
    has_g10: bool,
    has_g000: bool,
    has_g001: bool,
    has_g0000: bool,
};

fn buildTopology(has_c2: bool, has_g01: bool, has_g10: bool, has_g000: bool, has_g001: bool, has_g0000: bool) Topology {
    var topo: Topology = .{
        .w = 0,
        .parents = @splat(-1),
        .depth = @splat(0),
        .max_depth = 0,
        .has_c2 = has_c2,
        .has_g01 = has_g01,
        .has_g10 = has_g10,
        .has_g000 = has_g000,
        .has_g001 = has_g000 and has_g001,
        .has_g0000 = has_g000 and has_g0000,
    };
    const addNode = struct {
        fn f(t: *Topology, parent: i32) i32 {
            const idx = t.w;
            t.parents[idx] = parent;
            if (parent >= 0) {
                const d = t.depth[@intCast(parent)] + 1;
                t.depth[idx] = d;
                if (d > t.max_depth) t.max_depth = d;
            }
            t.w += 1;
            return @intCast(idx);
        }
    }.f;

    _ = addNode(&topo, -1); // 0: t1
    const c0 = addNode(&topo, 0); // 1: c0
    const c1 = addNode(&topo, 0); // 2: c1
    if (topo.has_c2) _ = addNode(&topo, 0);
    const g00 = addNode(&topo, c0);
    if (topo.has_g01) _ = addNode(&topo, c0);
    if (topo.has_g10) _ = addNode(&topo, c1);
    if (topo.has_g000) {
        const g000 = addNode(&topo, g00);
        if (topo.has_g001) _ = addNode(&topo, g00);
        if (topo.has_g0000) _ = addNode(&topo, g000);
    }
    return topo;
}

/// Static asymmetric tree topology for verify width `4..10`.
pub fn topologyFor(w_in: usize) Topology {
    return switch (std.math.clamp(w_in, MIN_TREE_MTP_W, MAX_TREE_MTP_W)) {
        4 => buildTopology(false, false, false, false, false, false),
        5 => buildTopology(false, false, true, false, false, false),
        6 => buildTopology(false, false, true, true, false, false),
        7 => buildTopology(false, true, true, true, false, false),
        8 => buildTopology(false, true, true, true, false, true),
        9 => buildTopology(true, true, true, true, false, true),
        10 => buildTopology(true, true, true, true, true, true),
        else => unreachable,
    };
}

/// Static topology trimmed to stay within `[min_depth, max_depth]`; null when no branched tree fits.
pub fn topologyForBounds(w_in: usize, min_depth: u32, max_depth_cap: u32) ?Topology {
    if (max_depth_cap < 2) return null;
    const base = topologyFor(w_in);
    const has_g000 = base.has_g000 and max_depth_cap >= 3;
    const has_g001 = base.has_g001 and has_g000;
    const has_g0000 = base.has_g0000 and max_depth_cap >= 4;
    const topo = buildTopology(base.has_c2, base.has_g01, base.has_g10, has_g000, has_g001, has_g0000);
    if (min_depth > @as(u32, @intCast(topo.max_depth))) return null;
    return topo;
}

/// Parse `MLX_SERVE_MTP_TREE`: unset/0/off/false -> null, 1/on/true -> default width 4, 4..10 -> static width.
pub fn parseTreeWidth(raw: ?[]const u8) ?usize {
    const text = raw orelse return null;
    if (text.len == 0 or std.ascii.eqlIgnoreCase(text, "0") or std.ascii.eqlIgnoreCase(text, "off") or std.ascii.eqlIgnoreCase(text, "false")) return null;
    if (std.ascii.eqlIgnoreCase(text, "1") or std.ascii.eqlIgnoreCase(text, "on") or std.ascii.eqlIgnoreCase(text, "true")) return DEFAULT_TREE_MTP_W;
    const n = std.fmt.parseInt(usize, text, 10) catch return null;
    if (n == 0) return null;
    return std.math.clamp(n, MIN_TREE_MTP_W, MAX_TREE_MTP_W);
}

pub fn configuredWidth() ?usize {
    if (width_override) |w| {
        if (w == 0) return null;
        return std.math.clamp(w, MIN_TREE_MTP_W, MAX_TREE_MTP_W);
    }
    const raw = env.get(.MLX_SERVE_MTP_TREE) orelse return null;
    return parseTreeWidth(std.mem.span(raw));
}

fn effectiveMaxDepth(self: *const Generator) u32 {
    const b = depth_bounds.active;
    var cap: u32 = if (self.mtp_depth > 0) self.mtp_depth else mtp_mod.MAX_DEPTH;
    if (b.max != 0) cap = @min(cap, b.max);
    return cap;
}

fn resolvedTopology(self: *const Generator) ?Topology {
    const w = configuredWidth() orelse return null;
    return topologyForBounds(w, depth_bounds.active.min, effectiveMaxDepth(self));
}

/// Returns true iff this generator should execute a zero-sync static-width Tree-MTP round.
/// Called from `mtpRoundBegin` after serial-block checks and `mtpLookupChain`.
pub fn eligible(self: *const Generator) bool {
    if (configuredWidth() == null) return false;
    if (self.done) return false;
    const head = self.mtp orelse return false;
    if (head != .plugin) return false;
    const mc = self.mtp_cache orelse return false;
    if (mc != .plugin) return false;
    if (!self.has_last_hidden) return false;
    if (specDecodeUnsupported(self.sampling, self.logprobs_n)) return false;
    if (self.sampling.keyed) return false;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return false;
    if (mtpPinnedDepth() != null) return false;
    if (resolvedTopology(self) == null) return false;
    if (head.plugin.heads > 1 or head.plugin.onRanks()) return false;
    const pb = self.xfm.config.plugin orelse return false;
    if (!pb.parsed.caps.spec_tree or !pb.parsed.caps.head_spec_tree) return false;
    if (self.spec_disabled_runtime) return false;
    if (self.mtp_serial_left > 0 or self.mtp_serial_exit != .none) return false;
    if (self.mtp_planner_owned or self.mtp_batch_head or self.mtp_serial_accept) return false;
    if (self.mtp_pre_draft != null) return false;
    if (self.dflash != null) return false;
    if (self.ctx.mrope_pos != null) return false;
    if (!mtp_mod.mtpCtxWithinLimit(generate_mod.max_mtp_ctx, self.mtpKvLen())) return false;
    if (self.ctx.ssm_entries == null and !self.xfm.config.caps().verify_truncates) return false;
    if (self.mtp_hist_stash) |st| {
        if (st.pad != null) return false;
    }
    return true;
}

/// Extract top-K lazy `[1]` int32 token ids from a `Shortlist` (`cands: [32]`, `exact: [1, 1, 32]`).
fn lazyShortlistTopK(sl: mtp_mod.Shortlist, comptime K: usize, s: mlx.mlx_stream) ![K]Array {
    var out: [K]Array = @splat(.{ .ctx = null });
    var n_built: usize = 0;
    errdefer for (out[0..n_built]) |a| {
        _ = mlx.mlx_array_free(a);
    };

    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, sl.exact, &[_]c_int{@intCast(mlx.mlx_array_size(sl.cands))}, 1, s));

    if (K == 1) {
        var am = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(am);
        try mlx.check(mlx.mlx_argmax_axis(&am, flat, 0, false, s));
        var picked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(picked);
        try mlx.check(mlx.mlx_take_axis(&picked, sl.cands, am, 0, s));
        var reshaped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(reshaped);
        try mlx.check(mlx.mlx_reshape(&reshaped, picked, &[_]c_int{1}, 1, s));
        var id = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(id);
        try mlx.check(mlx.mlx_astype(&id, reshaped, .int32, s));
        out[0] = id;
        return out;
    }

    var neg_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg_flat);
    try mlx.check(mlx.mlx_negative(&neg_flat, flat, s));
    var ord = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ord);
    try mlx.check(mlx.mlx_argsort_axis(&ord, neg_flat, 0, s));

    for (0..K) |i| {
        const ic: c_int = @intCast(i);
        var idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx);
        try mlx.check(mlx.mlx_slice(&idx, ord, &[_]c_int{ic}, 1, &[_]c_int{ic + 1}, 1, &[_]c_int{1}, 1, s));
        var picked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(picked);
        try mlx.check(mlx.mlx_take_axis(&picked, sl.cands, idx, 0, s));
        var id = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(id);
        try mlx.check(mlx.mlx_astype(&id, picked, .int32, s));
        out[i] = id;
        n_built += 1;
    }
    return out;
}

/// Extract top-K lazy `[1]` int32 token ids from full target `lm_head` logits (fallback when no coarse head).
fn lazyLogitsTopK(
    head: *plugin_head.Head,
    xfm: *Transformer,
    x_11h: Array,
    suppress_mask: ?Array,
    comptime K: usize,
) ![K]Array {
    const s = xfm.s;
    const raw_logits = try mtp_mod.targetLmHead(head, xfm, x_11h, s);
    defer _ = mlx.mlx_array_free(raw_logits);
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    if (suppress_mask) |m| {
        try applySuppressMask(&masked, raw_logits, m, s);
    } else {
        try mlx.check(mlx.mlx_array_set(&masked, raw_logits));
    }
    const v_len: c_int = @intCast(mlx.mlx_array_size(masked));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, masked, &[_]c_int{v_len}, 1, s));

    var out: [K]Array = @splat(.{ .ctx = null });
    var n_built: usize = 0;
    errdefer for (out[0..n_built]) |a| {
        _ = mlx.mlx_array_free(a);
    };

    if (K == 1) {
        var am = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(am);
        try mlx.check(mlx.mlx_argmax_axis(&am, flat, 0, false, s));
        var reshaped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(reshaped);
        try mlx.check(mlx.mlx_reshape(&reshaped, am, &[_]c_int{1}, 1, s));
        var id = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(id);
        try mlx.check(mlx.mlx_astype(&id, reshaped, .int32, s));
        out[0] = id;
        return out;
    }

    var neg_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg_flat);
    try mlx.check(mlx.mlx_negative(&neg_flat, flat, s));
    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_argpartition_axis(&part, neg_flat, @intCast(K - 1), 0, s));
    var top_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_idx);
    try mlx.check(mlx.mlx_slice(&top_idx, part, &[_]c_int{0}, 1, &[_]c_int{@intCast(K)}, 1, &[_]c_int{1}, 1, s));
    var top_vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_vals);
    try mlx.check(mlx.mlx_take_axis(&top_vals, neg_flat, top_idx, 0, s));
    var ord = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ord);
    try mlx.check(mlx.mlx_argsort_axis(&ord, top_vals, 0, s));
    var sorted_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_ids);
    try mlx.check(mlx.mlx_take_axis(&sorted_ids, top_idx, ord, 0, s));

    for (0..K) |i| {
        const ic: c_int = @intCast(i);
        var sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sl);
        try mlx.check(mlx.mlx_slice(&sl, sorted_ids, &[_]c_int{ic}, 1, &[_]c_int{ic + 1}, 1, &[_]c_int{1}, 1, s));
        var id = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(id);
        try mlx.check(mlx.mlx_astype(&id, sl, .int32, s));
        out[i] = id;
        n_built += 1;
    }
    return out;
}

/// GPU-lazy top-K draft ids `[K]` of `[1]` int32 arrays from `[1, 1, H]` hidden state.
fn lazyTopK(
    head: *plugin_head.Head,
    xfm: *Transformer,
    x_11h: Array,
    suppress_mask: ?Array,
    comptime K: usize,
) ![K]Array {
    if (head.canRerankDrafts()) {
        if (try head.draftShortlist(xfm, x_11h, suppress_mask)) |sl_const| {
            var sl = sl_const;
            defer sl.deinit();
            return lazyShortlistTopK(sl, K, xfm.s);
        }
    }
    return lazyLogitsTopK(head, xfm, x_11h, suppress_mask, K);
}

/// Batched Step-2 GPU-lazy top-K readout for `[1, 2, H]` -> `(g00, g01)` for row 0, `(g10)` for row 1.
/// Computes top-32 shortlists for rows via the coarse head when loaded, else exact logits.
fn lazyRow2TopK(
    head: *plugin_head.Head,
    xfm: *Transformer,
    h_2: Array,
    suppress_mask: ?Array,
) !struct { g00: Array, g01: Array, g10: Array } {
    const s = xfm.s;
    const hsh = mlx.getShape(h_2);
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_reshape(&rows, h_2, &[_]c_int{ 2, 1, hsh[2] }, 3, s));

    var sls: [2]mtp_mod.Shortlist = undefined;
    if (try head.draftShortlistsBatched(xfm, rows, suppress_mask, &sls)) {
        defer for (&sls) |*sl| sl.deinit();
        const r0 = try lazyShortlistTopK(sls[0], 2, s);
        errdefer {
            _ = mlx.mlx_array_free(r0[0]);
            _ = mlx.mlx_array_free(r0[1]);
        }
        const r1 = try lazyShortlistTopK(sls[1], 1, s);
        return .{ .g00 = r0[0], .g01 = r0[1], .g10 = r1[0] };
    }

    const h_c0 = try sliceHiddenRow(h_2, 0, s);
    defer _ = mlx.mlx_array_free(h_c0);
    const h_c1 = try sliceHiddenRow(h_2, 1, s);
    defer _ = mlx.mlx_array_free(h_c1);
    const r0 = try lazyLogitsTopK(head, xfm, h_c0, suppress_mask, 2);
    errdefer {
        _ = mlx.mlx_array_free(r0[0]);
        _ = mlx.mlx_array_free(r0[1]);
    }
    const r1 = try lazyLogitsTopK(head, xfm, h_c1, suppress_mask, 1);
    return .{ .g00 = r0[0], .g01 = r0[1], .g10 = r1[0] };
}

pub const SampledWalk = struct {
    accepted: u32,
    next_pending: u32,
};

/// Lossless exact subset-rejection walk over GPU-gathered child probabilities `child_p[c - 1]`
/// (`c = 1..w-1`), per-node GPU residual-mass flags `has_res[0..w]` (`0` = no mass outside children),
/// and per-node GPU-sampled residual/bonus tokens `res_tok[0..w]`.
pub fn walkTreeSampledGpu(
    parents: []const i32,
    toks: []const i32,
    child_p: []const f32,
    has_res: []const i32,
    res_tok: []const i32,
    eos_token_ids: []const u32,
    rng: std.Random,
    path_rows: *[MAX_W]u32,
) SampledWalk {
    path_rows[0] = 0;
    var accepted: u32 = 0;
    walk: while (true) {
        const cur: usize = path_rows[accepted];
        var children: [MAX_W]usize = undefined;
        var child_toks: [MAX_W]u32 = undefined;
        var child_ps: [MAX_W]f32 = undefined;
        var n_ch: usize = 0;
        for (1..parents.len) |c| {
            if (parents[c] != @as(i32, @intCast(cur))) continue;
            const tk: u32 = @intCast(toks[c]);
            var dup = false;
            for (child_toks[0..n_ch]) |prev| {
                if (prev == tk) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            children[n_ch] = c;
            child_toks[n_ch] = tk;
            child_ps[n_ch] = child_p[c - 1];
            n_ch += 1;
        }

        var sum_c: f32 = 0;
        var max_c_idx: usize = 0;
        var max_c_p: f32 = -1.0;
        const u: f32 = rng.float(f32);
        for (0..n_ch) |j| {
            const pc: f32 = child_ps[j];
            if (pc > max_c_p) {
                max_c_p = pc;
                max_c_idx = j;
            }
            sum_c += pc;
            if (u < sum_c) {
                const tk = child_toks[j];
                if (isEosId(tk, eos_token_ids)) return .{ .accepted = accepted, .next_pending = tk };
                accepted += 1;
                path_rows[accepted] = @intCast(children[j]);
                continue :walk;
            }
        }

        if (n_ch > 0 and (has_res[cur] == 0 or sum_c >= 1.0 - 1e-6)) {
            const tk = child_toks[max_c_idx];
            if (isEosId(tk, eos_token_ids)) return .{ .accepted = accepted, .next_pending = tk };
            accepted += 1;
            path_rows[accepted] = @intCast(children[max_c_idx]);
            continue :walk;
        }

        return .{ .accepted = accepted, .next_pending = @intCast(res_tok[cur]) };
    }
}

/// Lossless exact subset-rejection sampling down a verified draft tree (host reference).
/// At each node `u`, accepts distinct child `c` with `p_target(tok[c])` (stopping before EOS),
/// or rejects all children and draws from the exact renormalized residual outside `u`'s children.
pub fn walkTreeSampled(
    parents: []const i32,
    toks: []const i32,
    probs_flat: []const f32,
    vocab: usize,
    eos_token_ids: []const u32,
    rng: std.Random,
    path_rows: *[MAX_W]u32,
) SampledWalk {
    path_rows[0] = 0;
    var accepted: u32 = 0;
    walk: while (true) {
        const cur: usize = path_rows[accepted];
        const row = probs_flat[cur * vocab .. (cur + 1) * vocab];

        var children: [MAX_W]usize = undefined;
        var child_toks: [MAX_W]u32 = undefined;
        var n_ch: usize = 0;
        for (1..parents.len) |c| {
            if (parents[c] != @as(i32, @intCast(cur))) continue;
            const tk: u32 = @intCast(toks[c]);
            var dup = false;
            for (child_toks[0..n_ch]) |prev| {
                if (prev == tk) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            children[n_ch] = c;
            child_toks[n_ch] = tk;
            n_ch += 1;
        }

        var sum_c: f32 = 0;
        var max_c_idx: usize = 0;
        var max_c_p: f32 = -1.0;
        const u: f32 = rng.float(f32);
        for (0..n_ch) |j| {
            const pc: f32 = row[child_toks[j]];
            if (pc > max_c_p) {
                max_c_p = pc;
                max_c_idx = j;
            }
            sum_c += pc;
            if (u < sum_c) {
                const tk = child_toks[j];
                if (isEosId(tk, eos_token_ids)) return .{ .accepted = accepted, .next_pending = tk };
                accepted += 1;
                path_rows[accepted] = @intCast(children[j]);
                continue :walk;
            }
        }

        if (n_ch > 0 and sum_c >= 1.0 - 1e-7) {
            const tk = child_toks[max_c_idx];
            if (isEosId(tk, eos_token_ids)) return .{ .accepted = accepted, .next_pending = tk };
            accepted += 1;
            path_rows[accepted] = @intCast(children[max_c_idx]);
            continue :walk;
        }

        const rem: f32 = @max(0.0, 1.0 - sum_c);
        const r: f32 = rng.float(f32) * rem;
        var acc: f32 = 0;
        var fallback: u32 = if (n_ch > 0) child_toks[max_c_idx] else 0;
        for (0..vocab) |v| {
            const pv = row[v];
            if (pv <= 0) continue;
            const vu: u32 = @intCast(v);
            var is_ch = false;
            for (child_toks[0..n_ch]) |ct| {
                if (ct == vu) {
                    is_ch = true;
                    break;
                }
            }
            if (is_ch) continue;
            fallback = vu;
            acc += pv;
            if (r < acc) return .{ .accepted = accepted, .next_pending = vu };
        }
        return .{ .accepted = accepted, .next_pending = fallback };
    }
}

fn sliceHiddenRow(src: Array, row: c_int, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(src);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, src, &[_]c_int{ 0, row, 0 }, 3, &[_]c_int{ 1, row + 1, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    return out;
}

fn concatIds(parts: []const Array, s: mlx.mlx_stream) !Array {
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    return out;
}

fn concatHidden(a_arr: Array, b_arr: Array, s: mlx.mlx_stream) !Array {
    const parts = [_]Array{ a_arr, b_arr };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, s));
    return out;
}

fn headStepMixedArr(
    head: *plugin_head.Head,
    xfm: *Transformer,
    ref: *PluginRef,
    id_arr: Array,
    h_in: Array,
    rope_offset: usize,
    opens: bool,
) !Array {
    const out = try head.forward(xfm, ref, id_arr, h_in, @intCast(rope_offset), .mixed, null, opens);
    if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
    if (out.rerank_x.ctx != null) {
        _ = mlx.mlx_array_free(out.hidden_next);
        return out.rerank_x;
    }
    return out.hidden_next;
}

pub fn step(self: *Generator, allocator: std.mem.Allocator, round_watch: io_util.Stopwatch) !?DrafterStepResult {
    const topo = resolvedTopology(self) orelse return error.TreeMtpIneligible;
    const w = topo.w;
    const xfm = self.xfm;
    const s = xfm.s;
    const t1: u32 = self.next_token_id;
    const head: *plugin_head.Head = self.mtp.?.plugin;
    const mc = &self.mtp_cache.?;
    const plugin_ref = &mc.plugin;
    const mtp_off0: usize = mtpRoundOff0(self.mtp_hist_stash, mc.step());

    var node_arrs: [MAX_W]Array = @splat(.{ .ctx = null });
    defer for (&node_arrs) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };

    const t1_buf = [_]i32{@intCast(t1)};
    node_arrs[0] = mlx.mlx_array_new_data(&t1_buf, &[_]c_int{1}, 1, .int32);

    const h_1: Array = blk: {
        if (self.mtp_hist_stash) |st_val| {
            var st = st_val;
            self.mtp_hist_stash = null;
            defer st.deinit();
            try mc.truncate(st.off0, s);
            const merged_ids = try concatIds(&.{ st.ids, node_arrs[0] }, s);
            defer _ = mlx.mlx_array_free(merged_ids);
            const merged_hid = try concatHidden(st.hidden, self.last_hidden, s);
            defer _ = mlx.mlx_array_free(merged_hid);
            break :blk try headStepMixedArr(head, xfm, plugin_ref, merged_ids, merged_hid, st.off0, true);
        }
        break :blk try headStepMixedArr(head, xfm, plugin_ref, node_arrs[0], self.last_hidden, mtp_off0, true);
    };
    defer _ = mlx.mlx_array_free(h_1);
    const l1_len: usize = mtp_off0 + 1;

    var slot_w: usize = 1;
    if (topo.has_c2) {
        const top1 = try lazyTopK(head, xfm, h_1, self.sampling.suppress_mask, 3);
        node_arrs[slot_w] = top1[0]; // c0 (node 1)
        slot_w += 1;
        node_arrs[slot_w] = top1[1]; // c1 (node 2)
        slot_w += 1;
        node_arrs[slot_w] = top1[2]; // c2 (node 3)
        slot_w += 1;
    } else {
        const top1 = try lazyTopK(head, xfm, h_1, self.sampling.suppress_mask, 2);
        node_arrs[slot_w] = top1[0]; // c0 (node 1)
        slot_w += 1;
        node_arrs[slot_w] = top1[1]; // c1 (node 2)
        slot_w += 1;
    }

    var h_c0: Array = .{ .ctx = null };
    defer if (h_c0.ctx != null) {
        _ = mlx.mlx_array_free(h_c0);
    };
    const g00_slot = slot_w;
    if (topo.has_g10) {
        const id2 = try concatIds(&.{ node_arrs[1], node_arrs[2] }, s);
        defer _ = mlx.mlx_array_free(id2);
        const hid2 = try concatHidden(h_1, h_1, s);
        defer _ = mlx.mlx_array_free(hid2);
        const id_tree = specTreeFor(&.{ -1, -1 }, &.{ 0, 0 }, 0);
        defer id_tree.deinit();
        const abi_id_tree: abi.Tree = .{
            .table = .{ .ctx = id_tree.parents.ctx },
            .depth = .{ .ctx = id_tree.attn.depth.ctx },
            .path = .{ .ctx = id_tree.attn.path.ctx },
            .max_depth = id_tree.attn.max_depth,
        };
        const h_2 = try head.forwardTree(plugin_ref, id2, hid2, @intCast(l1_len), abi_id_tree);
        defer _ = mlx.mlx_array_free(h_2);

        try mc.truncate(l1_len + 1, s);

        const r2 = try lazyRow2TopK(head, xfm, h_2, self.sampling.suppress_mask);
        node_arrs[slot_w] = r2.g00;
        slot_w += 1;
        if (topo.has_g01) {
            node_arrs[slot_w] = r2.g01;
            slot_w += 1;
        } else {
            _ = mlx.mlx_array_free(r2.g01);
        }
        node_arrs[slot_w] = r2.g10;
        slot_w += 1;
        if (topo.has_g000) h_c0 = try sliceHiddenRow(h_2, 0, s);
    } else {
        h_c0 = try headStepMixedArr(head, xfm, plugin_ref, node_arrs[1], h_1, l1_len, false);
        if (topo.has_g01) {
            const top2 = try lazyTopK(head, xfm, h_c0, self.sampling.suppress_mask, 2);
            node_arrs[slot_w] = top2[0];
            slot_w += 1;
            node_arrs[slot_w] = top2[1];
            slot_w += 1;
        } else {
            const top2 = try lazyTopK(head, xfm, h_c0, self.sampling.suppress_mask, 1);
            node_arrs[slot_w] = top2[0];
            slot_w += 1;
        }
    }

    if (topo.has_g000) {
        const h_3 = try headStepMixedArr(head, xfm, plugin_ref, node_arrs[g00_slot], h_c0, l1_len + 1, false);
        defer _ = mlx.mlx_array_free(h_3);
        const g000_slot = slot_w;
        if (topo.has_g001) {
            const top3 = try lazyTopK(head, xfm, h_3, self.sampling.suppress_mask, 2);
            node_arrs[slot_w] = top3[0];
            slot_w += 1;
            node_arrs[slot_w] = top3[1];
            slot_w += 1;
        } else {
            const top3 = try lazyTopK(head, xfm, h_3, self.sampling.suppress_mask, 1);
            node_arrs[slot_w] = top3[0];
            slot_w += 1;
        }
        if (topo.has_g0000) {
            const h_4 = try headStepMixedArr(head, xfm, plugin_ref, node_arrs[g000_slot], h_3, l1_len + 2, false);
            defer _ = mlx.mlx_array_free(h_4);
            const top4 = try lazyTopK(head, xfm, h_4, self.sampling.suppress_mask, 1);
            node_arrs[slot_w] = top4[0];
            slot_w += 1;
        }
    }
    std.debug.assert(slot_w == w);

    const flat_verify = try concatIds(node_arrs[0..w], s);
    defer _ = mlx.mlx_array_free(flat_verify);
    var verify_input = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(verify_input);
    try mlx.check(mlx.mlx_reshape(&verify_input, flat_verify, &[_]c_int{ 1, @intCast(w) }, 2, s));
    {
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, verify_input);
        try mlx.check(mlx.mlx_async_eval(ev));
    }

    // ── Phase 2: Pipelined trunk tree verify forward ──
    const anchor_pos = self.ctx.moe_seq_offset.*;
    const kv_step_snap = self.ctx.cache.step;
    var spec_tree = specTreeFor(topo.parents[0..w], topo.depth[0..w], topo.max_depth);
    defer spec_tree.deinit();

    var new_hidden = mlx.mlx_array_new();
    defer if (new_hidden.ctx != null) {
        _ = mlx.mlx_array_free(new_hidden);
    };
    var verify_hidden_all = mlx.mlx_array_new();
    defer if (verify_hidden_all.ctx != null) {
        _ = mlx.mlx_array_free(verify_hidden_all);
    };

    defer if (self.ctx.ssm_entries) |entries| {
        for (entries) |*entry| transformer_mod.ssmFreeSpecCapture(entry);
    };
    self.ctx.tree = &spec_tree;
    self.ctx.capture_ssm_seq = self.ctx.ssm_entries != null;
    self.ctx.spec_verify = true;
    self.ctx.pipeline_build = VERIFY_PIPELINE_LAYERS;
    const verify_logits = xfm.forwardWithCaptureAll(&self.ctx, verify_input, &new_hidden, &verify_hidden_all) catch |e| {
        self.ctx.tree = null;
        self.ctx.capture_ssm_seq = false;
        self.ctx.spec_verify = false;
        self.ctx.pipeline_build = 0;
        return e;
    };
    self.ctx.tree = null;
    self.ctx.capture_ssm_seq = false;
    self.ctx.spec_verify = false;
    self.ctx.pipeline_build = 0;
    defer _ = mlx.mlx_array_free(verify_logits);

    // ── Phase 3: ONE single sync evaluating [verify_input, verify_verdict] ──
    var toks: [MAX_W]i32 = undefined;
    var path_rows: [MAX_W]u32 = undefined;
    var accepted: u32 = 0;
    var next_pending: u32 = 0;
    if (self.sampling.temperature <= 0.01) {
        var am = try verifyArgmax(verify_logits, self.sampling.suppress_mask, s);
        defer am.deinit();
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, verify_input);
        _ = mlx.mlx_vector_array_append_value(ev, am.lazy());
        try mlx.check(mlx.mlx_eval(ev));
        const tok_ptr = mlx.mlx_array_data_int32(verify_input) orelse return error.NullArrayData;
        @memcpy(toks[0..w], tok_ptr[0..w]);
        const ids = try am.ids(w);
        accepted = walkTree(topo.parents[0..w], toks[0..w], ids[0..w], self.eos_token_ids, &path_rows);
        accepted = capAcceptedForTokenBudget(accepted, self.completion_tokens, self.max_tokens);
        next_pending = @intCast(ids[path_rows[accepted]]);
    } else {
        const probs_raw = try probsAllPositions(verify_logits, self.sampling, s);
        defer _ = mlx.mlx_array_free(probs_raw);
        var probs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(probs);
        if (mlx.mlx_array_dtype(probs_raw) == .float32) {
            try mlx.check(mlx.mlx_array_set(&probs, probs_raw));
        } else {
            try mlx.check(mlx.mlx_astype(&probs, probs_raw, .float32, s));
        }
        const psh = mlx.getShape(probs);
        const vocab: c_int = psh[psh.len - 1];

        var rows: [MAX_W]Array = @splat(.{ .ctx = null });
        defer for (rows[0..w]) |r| if (r.ctx != null) {
            _ = mlx.mlx_array_free(r);
        };
        for (0..w) |u| {
            const uc: c_int = @intCast(u);
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, probs, &[_]c_int{ 0, uc, 0 }, 3, &[_]c_int{ 1, uc + 1, vocab }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            rows[u] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&rows[u], sl, &[_]c_int{vocab}, 1, s));
        }

        // Gather only the w-1 child probabilities on GPU ([w-1] f32).
        var cp_parts: [MAX_W]Array = @splat(.{ .ctx = null });
        defer for (cp_parts[0 .. w - 1]) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (1..w) |c| {
            const p: usize = @intCast(topo.parents[c]);
            cp_parts[c - 1] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_take_axis(&cp_parts[c - 1], rows[p], node_arrs[c], 0, s));
        }
        const child_p = try concatIds(cp_parts[0 .. w - 1], s);
        defer _ = mlx.mlx_array_free(child_p);

        // Pre-sample one exact residual (or bonus, at leaves) token per node on GPU ([w] int32).
        var indices = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(indices);
        try mlx.check(mlx.mlx_arange(&indices, 0.0, @floatFromInt(vocab), 1.0, .int32, s));
        const zero_f = mlx.mlx_array_new_float(0.0);
        defer _ = mlx.mlx_array_free(zero_f);

        const one_i32 = mlx.mlx_array_new_int(1);
        defer _ = mlx.mlx_array_free(one_i32);
        var dist_rows: [MAX_W]Array = @splat(.{ .ctx = null });
        defer for (dist_rows[0..w]) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        var has_res_parts: [MAX_W]Array = @splat(.{ .ctx = null });
        defer for (has_res_parts[0..w]) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (0..w) |u| {
            var is_ch_mask = mlx.mlx_array_new();
            var has_ch = false;
            defer if (is_ch_mask.ctx != null) {
                _ = mlx.mlx_array_free(is_ch_mask);
            };
            for (1..w) |c| {
                if (topo.parents[c] != @as(i32, @intCast(u))) continue;
                var eq = mlx.mlx_array_new();
                mlx.check(mlx.mlx_equal(&eq, indices, node_arrs[c], s)) catch |e| {
                    _ = mlx.mlx_array_free(eq);
                    return e;
                };
                if (!has_ch) {
                    is_ch_mask = eq;
                    has_ch = true;
                } else {
                    var any_ch = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(eq);
                    try mlx.check(mlx.mlx_logical_or(&any_ch, is_ch_mask, eq, s));
                    _ = mlx.mlx_array_free(is_ch_mask);
                    is_ch_mask = any_ch;
                }
            }
            dist_rows[u] = mlx.mlx_array_new();
            has_res_parts[u] = mlx.mlx_array_new();
            if (has_ch) {
                var masked = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(masked);
                try mlx.check(mlx.mlx_where(&masked, is_ch_mask, zero_f, rows[u], s));
                var total = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(total);
                try mlx.check(mlx.mlx_sum(&total, masked, false, s));
                var pos = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pos);
                try mlx.check(mlx.mlx_greater(&pos, total, zero_f, s));
                try mlx.check(mlx.mlx_where(&dist_rows[u], pos, masked, rows[u], s));
                var pos_i32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pos_i32);
                try mlx.check(mlx.mlx_astype(&pos_i32, pos, .int32, s));
                try mlx.check(mlx.mlx_reshape(&has_res_parts[u], pos_i32, &[_]c_int{1}, 1, s));
            } else {
                try mlx.check(mlx.mlx_array_set(&dist_rows[u], rows[u]));
                try mlx.check(mlx.mlx_reshape(&has_res_parts[u], one_i32, &[_]c_int{1}, 1, s));
            }
        }
        const has_res = try concatIds(has_res_parts[0..w], s);
        defer _ = mlx.mlx_array_free(has_res);
        var dist_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dist_2d);
        {
            const dvec = mlx.mlx_vector_array_new_data(&dist_rows, w);
            defer _ = mlx.mlx_vector_array_free(dvec);
            try mlx.check(mlx.mlx_stack_axis(&dist_2d, dvec, 0, s));
        }
        var log_d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(log_d);
        try mlx.check(mlx.mlx_log(&log_d, dist_2d, s));
        const key = seedKey(self.mtpSamplingDraw(self.sampling));
        defer _ = mlx.mlx_array_free(key);
        var drawn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(drawn);
        try mlx.check(mlx.mlx_random_categorical(&drawn, log_d, -1, key, s));
        var res_tok = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(res_tok);
        try mlx.check(mlx.mlx_astype(&res_tok, drawn, .int32, s));

        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, verify_input);
        _ = mlx.mlx_vector_array_append_value(ev, child_p);
        _ = mlx.mlx_vector_array_append_value(ev, has_res);
        _ = mlx.mlx_vector_array_append_value(ev, res_tok);
        try mlx.check(mlx.mlx_eval(ev));

        const tok_ptr = mlx.mlx_array_data_int32(verify_input) orelse return error.NullArrayData;
        @memcpy(toks[0..w], tok_ptr[0..w]);
        const cp_ptr = mlx.mlx_array_data_float32(child_p) orelse return error.NullArrayData;
        const has_res_ptr = mlx.mlx_array_data_int32(has_res) orelse return error.NullArrayData;
        const res_ptr = mlx.mlx_array_data_int32(res_tok) orelse return error.NullArrayData;
        const sw = walkTreeSampledGpu(
            topo.parents[0..w],
            toks[0..w],
            cp_ptr[0 .. w - 1],
            has_res_ptr[0..w],
            res_ptr[0..w],
            self.eos_token_ids,
            self.prng.random(),
            &path_rows,
        );
        const raw_accepted = sw.accepted;
        accepted = capAcceptedForTokenBudget(raw_accepted, self.completion_tokens, self.max_tokens);
        next_pending = if (accepted < raw_accepted) @intCast(toks[path_rows[accepted + 1]]) else sw.next_pending;
    }

    var accepted_drafts: [MAX_W]u32 = undefined;
    for (0..accepted) |j| accepted_drafts[j] = @intCast(toks[path_rows[1 + j]]);
    if (self.thinkingTempBoundary(t1, accepted_drafts[0..accepted])) |idx_b| {
        accepted = @intCast(idx_b);
        next_pending = accepted_drafts[idx_b];
    }

    // ── Phase 4: Commit KV, GDP states, MTP history stash, and last_hidden ──
    const n_commit: usize = 1 + @as(usize, accepted);
    const gdn_captured = if (self.ctx.ssm_entries) |entries| blk: {
        for (entries) |*e| {
            if (ssmHasSpecCapture(e)) break :blk true;
        }
        break :blk false;
    } else false;
    if (self.ctx.ssm_entries != null and !gdn_captured) return error.MtpRollbackUnavailable;

    if (accepted < @as(u32, @intCast(topo.max_depth))) self.partial_rounds += 1;
    var moved = false;
    for (1..n_commit) |j| {
        if (path_rows[j] != j) moved = true;
    }
    if (moved) try self.ctx.cache.compactRows(anchor_pos, path_rows[1..n_commit], s);
    try self.ctx.cache.truncate(anchor_pos + n_commit, s);
    if (gdn_captured) self.ctx.cache.step = kv_step_snap;

    if (self.ctx.ssm_entries) |entries| {
        var conv_rows: [3]i32 = undefined;
        for (0..3) |i| {
            const dd: i32 = @as(i32, @intCast(accepted)) - 2 + @as(i32, @intCast(i));
            conv_rows[i] = if (dd < 0) dd + 3 else 3 + @as(i32, @intCast(path_rows[@intCast(dd)]));
        }
        var kept: [MAX_W]i32 = undefined;
        for (path_rows[0..n_commit], kept[0..n_commit]) |r, *k| k.* = @intCast(r);
        for (entries) |*entry| try transformer_mod.ssmCommitTreePath(entry, kept[0..n_commit], conv_rows, s);
    }
    self.ctx.moe_seq_offset.* = anchor_pos + n_commit;

    {
        std.debug.assert(self.mtp_hist_stash == null);
        var ids_buf: [MAX_W]i32 = undefined;
        for (0..n_commit) |j| ids_buf[j] = toks[path_rows[j]];
        const stash_ids = mlx.mlx_array_new_data(&ids_buf, &[_]c_int{@intCast(n_commit)}, 1, .int32);
        errdefer _ = mlx.mlx_array_free(stash_ids);

        var stash_hidden = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(stash_hidden);
        if (accepted == 0) {
            try mlx.check(mlx.mlx_array_set(&stash_hidden, self.last_hidden));
        } else {
            var idx_buf: [MAX_W]i32 = undefined;
            for (0..accepted) |j| idx_buf[j] = @intCast(path_rows[j]);
            const idx_arr = mlx.mlx_array_new_data(&idx_buf, &[_]c_int{@intCast(accepted)}, 1, .int32);
            defer _ = mlx.mlx_array_free(idx_arr);
            var taken = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(taken);
            try mlx.check(mlx.mlx_take_axis(&taken, verify_hidden_all, idx_arr, 1, s));
            const joined = try concatHidden(self.last_hidden, taken, s);
            _ = mlx.mlx_array_free(stash_hidden);
            stash_hidden = joined;
        }
        self.mtp_hist_stash = .{
            .ids = stash_ids,
            .hidden = stash_hidden,
            .n = n_commit,
            .off0 = mtp_off0,
            .pad = null,
        };
        for (0..n_commit) |j| self.mtp_hist_stash.?.host_ids[j] = @intCast(ids_buf[j]);
    }

    const next_last = try sliceHiddenRow(verify_hidden_all, @intCast(path_rows[accepted]), s);
    if (self.has_last_hidden) _ = mlx.mlx_array_free(self.last_hidden);
    self.last_hidden = next_last;
    self.has_last_hidden = true;

    const tokens = try allocator.alloc(u32, n_commit);
    errdefer allocator.free(tokens);
    for (0..n_commit) |j| tokens[j] = @intCast(toks[path_rows[j]]);
    for (tokens) |tk| try self.generated_ids.append(allocator, tk);

    self.mtp_attempted += 1;
    self.mtp_drafted_tokens += @intCast(w - 1);
    self.mtpRoundAcceptObserve(false, @intCast(w - 1), accepted);
    if (self.recall) |*rd| rd.noteHead(n_commit);
    self.mtp_after_lookup = false;
    self.mtp_ev_round_ms = mtpEmaMs(self.mtp_ev_round_ms, round_watch.read());
    self.mtpRoundUntimed();
    self.next_token_id = next_pending;
    self.advanceStep(@intCast(n_commit));
    return DrafterStepResult{
        .tokens = tokens,
        .accepted_tokens = accepted,
    };
}

// ── tests ──

const testing = std.testing;

test "mtp tree: parseTreeWidth defaults off and accepts on/1 and 4..10" {
    try testing.expectEqual(@as(?usize, null), parseTreeWidth(null));
    try testing.expectEqual(@as(?usize, null), parseTreeWidth(""));
    try testing.expectEqual(@as(?usize, null), parseTreeWidth("0"));
    try testing.expectEqual(@as(?usize, null), parseTreeWidth("off"));
    try testing.expectEqual(@as(?usize, null), parseTreeWidth("false"));
    try testing.expectEqual(@as(?usize, null), parseTreeWidth("bogus"));
    try testing.expectEqual(@as(?usize, DEFAULT_TREE_MTP_W), parseTreeWidth("1"));
    try testing.expectEqual(@as(?usize, DEFAULT_TREE_MTP_W), parseTreeWidth("on"));
    try testing.expectEqual(@as(?usize, DEFAULT_TREE_MTP_W), parseTreeWidth("true"));
    try testing.expectEqual(@as(?usize, 4), parseTreeWidth("2"));
    try testing.expectEqual(@as(?usize, 6), parseTreeWidth("6"));
    try testing.expectEqual(@as(?usize, 8), parseTreeWidth("8"));
    try testing.expectEqual(@as(?usize, 10), parseTreeWidth("12"));
}

test "mtp tree: topologyFor covers w=4..10 and topologyForBounds honors min/max depth" {
    for (4..11) |w| {
        const topo = topologyFor(w);
        try testing.expectEqual(w, topo.w);
        try testing.expectEqual(@as(i32, -1), topo.parents[0]);
        for (1..w) |i| {
            try testing.expect(topo.parents[i] >= 0 and topo.parents[i] < @as(i32, @intCast(i)));
            try testing.expectEqual(topo.depth[@intCast(topo.parents[i])] + 1, topo.depth[i]);
        }
        const expected_count: usize = 4 +
            @as(usize, @intFromBool(topo.has_c2)) +
            @as(usize, @intFromBool(topo.has_g01)) +
            @as(usize, @intFromBool(topo.has_g10)) +
            @as(usize, @intFromBool(topo.has_g000)) +
            @as(usize, @intFromBool(topo.has_g001)) +
            @as(usize, @intFromBool(topo.has_g0000));
        try testing.expectEqual(w, expected_count);
    }

    // max_depth_cap < 2 disables trees; max_depth_cap = 2 trims depth-3/4 nodes; min_depth > max_depth disables.
    try testing.expectEqual(@as(?Topology, null), topologyForBounds(6, 1, 1));
    const capped2 = topologyForBounds(6, 1, 2).?;
    try testing.expectEqual(@as(i32, 2), capped2.max_depth);
    try testing.expectEqual(@as(usize, 5), capped2.w);
    const capped3 = topologyForBounds(8, 1, 3).?;
    try testing.expectEqual(@as(i32, 3), capped3.max_depth);
    try testing.expectEqual(@as(usize, 7), capped3.w);
    try testing.expectEqual(@as(?Topology, null), topologyForBounds(6, 4, 8));
}

test "mtp tree: walkTreeSampled matches exact target distribution and stops before EOS" {
    const parents = [_]i32{ -1, 0, 0, 1, 1, 2 };
    const toks = [_]i32{ 0, 1, 2, 3, 4, 5 };
    const vocab: usize = 8;
    const p0 = [_]f32{ 0.05, 0.35, 0.25, 0.15, 0.08, 0.05, 0.04, 0.03 };
    var probs_flat: [6 * vocab]f32 = @splat(0);
    for (0..6) |r| {
        @memcpy(probs_flat[r * vocab .. (r + 1) * vocab], &p0);
    }

    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rng = prng.random();
    const trials: usize = 50_000;
    var first_counts: [vocab]usize = @splat(0);
    var accept_cnt: usize = 0;
    var path_rows: [MAX_W]u32 = undefined;
    for (0..trials) |_| {
        const res = walkTreeSampled(&parents, &toks, &probs_flat, vocab, &.{}, rng, &path_rows);
        if (res.accepted > 0) {
            accept_cnt += 1;
            first_counts[@intCast(toks[path_rows[1]])] += 1;
        } else {
            first_counts[res.next_pending] += 1;
        }
    }
    const tf: f64 = @floatFromInt(trials);
    for (0..vocab) |v| {
        const freq = @as(f64, @floatFromInt(first_counts[v])) / tf;
        try testing.expect(@abs(freq - p0[v]) < 0.01);
    }
    try testing.expect(@abs(@as(f64, @floatFromInt(accept_cnt)) / tf - 0.60) < 0.01);

    var one_hot: [6 * vocab]f32 = @splat(0);
    one_hot[2] = 1.0;
    one_hot[2 * vocab + 5] = 1.0;
    one_hot[5 * vocab + 7] = 1.0;
    const r1 = walkTreeSampled(&parents, &toks, &one_hot, vocab, &.{}, rng, &path_rows);
    try testing.expectEqual(@as(u32, 2), r1.accepted);
    try testing.expectEqual(@as(u32, 2), path_rows[1]);
    try testing.expectEqual(@as(u32, 5), path_rows[2]);
    try testing.expectEqual(@as(u32, 7), r1.next_pending);

    const r_eos = walkTreeSampled(&parents, &toks, &one_hot, vocab, &.{5}, rng, &path_rows);
    try testing.expectEqual(@as(u32, 1), r_eos.accepted);
    try testing.expectEqual(@as(u32, 5), r_eos.next_pending);

    // GPU-gathered path matches exact child acceptance, duplicate-child dedup, residual fallback, and EOS stop.
    const dup_parents = [_]i32{ -1, 0, 0, 1 };
    const dup_toks = [_]i32{ 0, 2, 2, 4 };
    const dup_cp = [_]f32{ 0.30, 0.30, 0.50 };
    const dup_has_res = [_]i32{ 1, 1, 1, 1 };
    const dup_res = [_]i32{ 7, 6, 6, 5 };
    var gpu_accept_root: usize = 0;
    var gpu_reject_root: usize = 0;
    for (0..trials) |_| {
        const gw = walkTreeSampledGpu(&dup_parents, &dup_toks, &dup_cp, &dup_has_res, &dup_res, &.{}, rng, &path_rows);
        if (gw.accepted > 0) {
            gpu_accept_root += 1;
            try testing.expectEqual(@as(u32, 1), path_rows[1]);
        } else {
            gpu_reject_root += 1;
            try testing.expectEqual(@as(u32, 7), gw.next_pending);
        }
    }
    try testing.expect(@abs(@as(f64, @floatFromInt(gpu_accept_root)) / tf - 0.30) < 0.01);
    try testing.expectEqual(trials, gpu_accept_root + gpu_reject_root);

    // Zero GPU residual mass forces accepting the highest-prob child even if u >= sum_c under FP32 drift.
    const zero_res = [_]i32{ 0, 1, 1, 1 };
    const drift_cp = [_]f32{ 0.0, 0.0, 0.0 };
    const gw_zero = walkTreeSampledGpu(&dup_parents, &dup_toks, &drift_cp, &zero_res, &dup_res, &.{}, rng, &path_rows);
    try testing.expectEqual(@as(u32, 1), gw_zero.accepted);
    try testing.expectEqual(@as(u32, 1), path_rows[1]);
    try testing.expectEqual(@as(u32, 6), gw_zero.next_pending);
}

test "mtp tree: eligible defaults off and guards plugin head, depth bounds, and unsupported callers" {
    const saved_w = width_override;
    const saved_b = depth_bounds.active;
    defer {
        width_override = saved_w;
        depth_bounds.active = saved_b;
    }

    var g1: Generator = undefined;
    g1.done = true;
    try testing.expect(!eligible(&g1));

    var g2: Generator = undefined;
    g2.done = false;
    g2.mtp = null;
    try testing.expect(!eligible(&g2));

    var g3: Generator = undefined;
    g3.done = false;
    g3.mtp = .{ .qwen4 = undefined };
    g3.mtp_cache = .{ .qwen = undefined };
    g3.has_last_hidden = true;
    g3.sampling = .{};
    g3.logprobs_n = 1;
    try testing.expect(!eligible(&g3));

    var g4: Generator = undefined;
    g4.done = false;
    g4.mtp = .{ .plugin = undefined };
    g4.mtp_cache = .{ .plugin = undefined };
    g4.has_last_hidden = true;
    g4.sampling = .{};
    g4.logprobs_n = 0;
    g4.mtp_depth = 3;
    // Default off when env var is unset and override is 0.
    width_override = 0;
    try testing.expect(!eligible(&g4));
    // Depth cap of 1 refuses tree even when width is enabled.
    width_override = 6;
    depth_bounds.active = .{ .min = 1, .max = 1 };
    try testing.expect(!eligible(&g4));
    // Pinned depth refuses tree.
    depth_bounds.active = .{ .min = 3, .max = 3 };
    try testing.expect(!eligible(&g4));
}
