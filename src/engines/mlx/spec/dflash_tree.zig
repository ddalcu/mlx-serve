//! DFlash draft-tree rounds.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const keyed_sample = @import("../sampling/keyed_sample.zig");
const transformer_mod = @import("../transformer.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const dflash_mod = @import("dflash/dflash.zig");
const DflashModel = dflash_mod.DflashModel;
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const Generator = @import("../generate/generator.zig").Generator;
const capAcceptedForTokenBudget = @import("verify.zig").capAcceptedForTokenBudget;
const dflashTraceEnabled = @import("mtp/trace.zig").dflashTraceEnabled;
const isEosId = @import("../../../sdk/request/stops.zig").isEosId;
const verifyArgmax = @import("verify.zig").verifyArgmax;

var dflash_tree_logged = false;
var dflash_copy_logged = false;
/// A verify forward goes to the GPU every this many layers while the rest
/// of its graph is built (27B tree rounds: 52.8 -> 50.3 ms).
pub const VERIFY_PIPELINE_LAYERS: u32 = 4;
/// Rows of a draft-tree verify: the pending token and up to 15 nodes.
pub const DFLASH_TREE_W = 16;
/// Anchor, seven draft positions and up to four alternatives.
pub const QWEN4_TREE_W = 12;
/// Context tokens that must back a copied continuation (TensorFold's
/// "confident" bar: shorter backing lost more rounds than it won at 4k-16k).
pub const DFLASH_COPY_MATCH = 24;
/// Tokens the copy lookup scans back over each round (the copy and the scan are per round).
pub const DFLASH_COPY_WINDOW = 65536;

/// `[m, k]` Gumbel noise each lattice position's candidates get from the
/// keyed draw of its verify row (generated index G + 1 + position).
pub fn treeNoise(self: *const Generator, allocator: std.mem.Allocator, lat: *const dflash_mod.Lattice) ![]f32 {
    const out = try allocator.alloc(f32, lat.m * lat.k);
    const base = self.sampling.position_base + self.generated_ids.items.len + 1;
    for (0..lat.m) |d| for (0..lat.k) |j| {
        out[d * lat.k + j] = keyed_sample.gumbel(self.sampling.seed.?, base + d, @intCast(lat.cands[d * lat.k + j]));
    };
    return out;
}

/// One DFlash2 round over a best-first draft TREE instead of the selector's
/// single path: every node is verified in one forward (each row the serial
/// step along its ancestors), the target's token walked down the tree from
/// the root, and the accepted path committed into the KV cache, the GDN
/// state and the assistant context.
/// Nodes a draft tree takes: on the tensor units a 16-row window costs
/// about what an 8-row one does, so 15 within the lattice's depth;
/// elsewhere a node per position.
pub fn dflashTreeNodes(m: u32) usize {
    return if (transformer_mod.naxAvailable()) DFLASH_TREE_W - 1 else @min(m, DFLASH_TREE_W - 1);
}

pub fn dflashTreeRound(
    self: *Generator,
    allocator: std.mem.Allocator,
    model: *DflashModel,
    dctx: *dflash_mod.DflashCtx,
    blk_hidden: ?mlx.mlx_array,
    draft_logits: ?mlx.mlx_array,
    shortlist: ?mlx.mlx_array,
    t1: u32,
    m: u32,
    anchor_pos: usize,
    kv_step_snap: usize,
    serial: bool,
    copy: []const u32,
) !DrafterStepResult {
    const xfm = self.xfm;
    const s = xfm.s;
    const MAX_W = DFLASH_TREE_W;
    const tracing = dflashTraceEnabled();
    var ph = io_util.Stopwatch.init(self.timer.io);
    const qwen4 = xfm.qwen4Trunk() != null;
    const max_nodes = if (qwen4) QWEN4_TREE_W - 1 else dflashTreeNodes(m);
    if (!dflash_tree_logged) {
        dflash_tree_logged = true;
        log.info("[dflash] draft trees engaged: up to {d} nodes a round\n", .{max_nodes});
    }

    // Rows: 0 = t1 (the root), then the lattice's best-first tree, or the
    // copied continuation as a chain.
    var w: usize = 1;
    var parents: [MAX_W]i32 = undefined;
    var depth: [MAX_W]i32 = undefined;
    var toks: [MAX_W]i32 = undefined;
    parents[0] = -1;
    depth[0] = 0;
    toks[0] = @intCast(t1);
    if (copy.len == 0) {
        var lat = try dflash_mod.lattice(shortlist, allocator, &model.selector.?, model.config.selector_top_k, blk_hidden.?, draft_logits.?, t1, s);
        defer lat.deinit(allocator);
        // A sampled target's scores carry its own noise at each position's candidates.
        const noise: ?[]f32 = if (serial) try self.treeNoise(allocator, &lat) else null;
        defer if (noise) |nz| allocator.free(nz);
        var tree = try dflash_mod.bestFirstTree(allocator, &lat, .{
            .max_nodes = max_nodes,
            .row_cost = if (qwen4) 0.125 else null,
            .tau = if (qwen4) 1.25 else 1.5,
            .edge_w = if (qwen4) 1.0 else 0.6,
            .temperature = if (serial) self.sampling.temperature else 1.0,
            .noise = noise,
        });
        defer tree.deinit(allocator);
        for (tree.tokens, tree.parents, tree.depth) |tok, par, d| {
            parents[w] = if (par < 0) 0 else par + 1;
            depth[w] = @intCast(d + 1);
            toks[w] = @intCast(tok);
            w += 1;
        }
    }
    if (copy.len > 0 and !dflash_copy_logged) {
        dflash_copy_logged = true;
        log.info("[dflash] context copy verified as the round's chain ({d} rows)\n", .{copy.len + 1});
    }
    for (copy, 1..) |tok, d| {
        parents[w] = @intCast(w - 1);
        depth[w] = @intCast(d);
        toks[w] = @intCast(tok);
        w += 1;
    }
    var max_depth: i32 = 0;
    for (depth[0..w]) |d| max_depth = @max(max_depth, d);
    if (tracing) {
        self.dflash_trace.add(.head, ph.read());
        ph.reset();
    }
    const spec_tree = Generator.specTreeFor(parents[0..w], depth[0..w], max_depth);
    defer spec_tree.deinit();
    const wc: c_int = @intCast(w);
    const verify_input = mlx.mlx_array_new_data(&toks, &[_]c_int{ 1, wc }, 2, .int32);
    defer _ = mlx.mlx_array_free(verify_input);

    const cap_out = try allocator.alloc(mlx.mlx_array, model.config.target_layer_ids.len);
    defer {
        for (cap_out) |a| _ = mlx.mlx_array_free(a);
        allocator.free(cap_out);
    }
    for (cap_out) |*a| a.* = mlx.mlx_array_new();
    var cl = transformer_mod.CaptureLayers{ .ids = model.config.captureIds(), .out = cap_out };
    self.ctx.capture_layers = &cl;
    self.ctx.capture_ssm_seq = self.ctx.ssm_entries != null;
    const prev_verify = self.ctx.spec_verify;
    if (qwen4) self.ctx.spec_verify = true;
    self.ctx.tree = &spec_tree;
    self.ctx.pipeline_build = VERIFY_PIPELINE_LAYERS;
    const verify_logits = xfm.forwardWith(&self.ctx, verify_input);
    self.ctx.capture_layers = null;
    self.ctx.capture_ssm_seq = false;
    self.ctx.tree = null;
    self.ctx.spec_verify = prev_verify;
    self.ctx.pipeline_build = 0;
    defer if (self.ctx.ssm_entries) |entries| {
        for (entries) |*entry| transformer_mod.ssmFreeSpecCapture(entry);
    };
    const logits = try verify_logits;
    self.dflash_attempted += 1;

    var targets = blk: {
        defer _ = mlx.mlx_array_free(logits);
        break :blk if (serial)
            try self.verifySerialSamplesAt(logits, w, depth[0..w])
        else
            try verifyArgmax(logits, self.sampling.suppress_mask, s);
    };
    defer targets.deinit();
    try mlx.check(mlx.mlx_array_eval(targets.lazy()));
    const ids = try targets.ids(w);
    if (tracing) {
        self.dflash_trace.add(.verify, ph.read());
        ph.reset();
    }

    // Walk the target's tokens down the tree.
    var path_rows: [MAX_W]u32 = undefined;
    var accepted: u32 = walkTree(parents[0..w], toks[0..w], ids[0..w], self.eos_token_ids, &path_rows);
    accepted = capAcceptedForTokenBudget(accepted, self.completion_tokens, self.max_tokens);
    const next_pending: u32 = @intCast(ids[path_rows[accepted]]);
    if (serial) self.sampling.draw = self.generated_ids.items.len + accepted + 2;
    // A copy that keeps nothing four rounds running pauses the copies.
    if (copy.len > 0) {
        self.dflash_copy_misses = if (accepted == 0) self.dflash_copy_misses + 1 else 0;
        if (self.dflash_copy_misses >= 4) {
            self.dflash_copy_misses = 0;
            self.dflash_copy_silent = 16;
        }
    }

    // Commit: the accepted path's KV rows move to consecutive positions,
    // the GDN state is the last kept node's, the conv window its path's.
    const n_commit: usize = 1 + @as(usize, accepted);
    // Qwen4 can update the drafter on the GPU while the host builds the recurrent replay.
    const early = qwen4 and !tracing;
    if (early) try appendTreeContext(allocator, model, dctx, cap_out, path_rows[0..n_commit], anchor_pos, false);
    var moved = false;
    for (1..n_commit) |j| {
        if (path_rows[j] != j) moved = true;
    }
    if (moved) try self.ctx.cache.compactRows(anchor_pos, path_rows[1..n_commit], s);
    try self.ctx.cache.truncate(anchor_pos + n_commit, s);
    self.ctx.cache.step = kv_step_snap;
    if (self.ctx.ssm_entries) |entries| {
        var conv_rows: [3]i32 = undefined;
        for (0..3) |i| {
            const dd: i32 = @as(i32, @intCast(accepted)) - 2 + @as(i32, @intCast(i));
            conv_rows[i] = if (dd < 0) dd + 3 else 3 + @as(i32, @intCast(path_rows[@intCast(dd)]));
        }
        var kept: [MAX_W]i32 = undefined;
        for (path_rows[0..n_commit], kept[0..n_commit]) |r, *k| k.* = @intCast(r);
        for (entries) |*entry| try transformer_mod.ssmCommitTreePath(entry, kept[0..n_commit], conv_rows, s);
        if (xfm.qwen4Trunk()) |t| try t.commitTreeAux(&self.ctx, kept[0..n_commit], w, anchor_pos);
    }
    self.ctx.moe_seq_offset.* = anchor_pos + n_commit;
    if (accepted + 1 < w) self.partial_rounds += 1;
    if (tracing) {
        self.dflash_trace.add(.accept, ph.read());
        ph.reset();
    }

    if (!early) {
        try appendTreeContext(allocator, model, dctx, cap_out, path_rows[0..n_commit], anchor_pos, tracing);
        if (tracing) self.dflash_trace.add(.append, ph.read());
    }

    const tokens = try allocator.alloc(u32, n_commit);
    for (0..n_commit) |j| tokens[j] = @intCast(toks[path_rows[j]]);
    for (tokens) |t| try self.generated_ids.append(allocator, t);
    self.dflash_accepted_tokens += accepted;
    self.next_token_id = next_pending;
    self.advanceStep(@intCast(n_commit));
    self.checkDflashRuntimeGate();
    if (self.completion_tokens >= self.max_tokens) {
        self.done = true;
        self.finish_reason = "length";
    }
    if (tracing) {
        self.dflashTraceRoundEnd(accepted);
        self.dflash_gap_watch = io_util.Stopwatch.init(self.timer.io);
    }
    return DrafterStepResult{ .tokens = tokens, .accepted_tokens = accepted };
}

fn appendTreeContext(allocator: std.mem.Allocator, model: *DflashModel, dctx: *dflash_mod.DflashCtx, cap_out: []const mlx.mlx_array, path: []const u32, anchor_pos: usize, sync: bool) !void {
    const s = model.s;
    const n_commit = path.len;
    var idx_buf: [DFLASH_TREE_W]i32 = undefined;
    for (0..n_commit) |j| idx_buf[j] = @intCast(path[j]);
    const idx = mlx.mlx_array_new_data(&idx_buf, &[_]c_int{@intCast(n_commit)}, 1, .int32);
    defer _ = mlx.mlx_array_free(idx);
    const kept = try allocator.alloc(mlx.mlx_array, cap_out.len);
    var kept_n: usize = 0;
    defer {
        for (kept[0..kept_n]) |a| _ = mlx.mlx_array_free(a);
        allocator.free(kept);
    }
    for (cap_out, kept) |full, *out| {
        out.* = mlx.mlx_array_new();
        kept_n += 1;
        try mlx.check(mlx.mlx_take_axis(out, full, idx, 1, s));
    }
    try dflash_mod.appendContext(model, dctx, kept, anchor_pos);
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    dctx.appendEvalArrays(eval_vec);
    try mlx.check(if (sync) mlx.mlx_eval(eval_vec) else mlx.mlx_async_eval(eval_vec));
}

/// Walk the target's predicted tokens down the verified tree from row 0,
/// stopping before any EOS token so `accepted` never walks past EOS and
/// `ids[path_rows[accepted]]` becomes `next_pending`.
pub fn walkTree(
    parents: []const i32,
    toks: []const i32,
    ids: []const i32,
    eos_token_ids: []const u32,
    path_rows: *[DFLASH_TREE_W]u32,
) u32 {
    path_rows[0] = 0;
    var accepted: u32 = 0;
    walk: while (true) {
        const cur = path_rows[accepted];
        const want: i32 = ids[cur];
        if (want >= 0 and isEosId(@intCast(want), eos_token_ids)) break;
        for (1..parents.len) |c| {
            if (parents[c] == @as(i32, @intCast(cur)) and toks[c] == want) {
                accepted += 1;
                path_rows[accepted] = @intCast(c);
                continue :walk;
            }
        }
        break;
    }
    return accepted;
}

test "walkTree stops before EOS and leaves next_pending on the EOS token" {
    const testing = std.testing;
    // Tree: 0(root=10) -> 1(20) -> 2(EOS=2) -> 3(30); also 1(20) -> 4(40).
    const parents = [_]i32{ -1, 0, 1, 2, 1 };
    const toks = [_]i32{ 10, 20, 2, 30, 40 };
    const ids = [_]i32{ 20, 2, 30, 99, 99 };
    const eos = [_]u32{2};
    var path_rows: [DFLASH_TREE_W]u32 = undefined;
    const accepted = walkTree(&parents, &toks, &ids, &eos, &path_rows);
    try testing.expectEqual(@as(u32, 1), accepted);
    try testing.expectEqual(@as(u32, 0), path_rows[0]);
    try testing.expectEqual(@as(u32, 1), path_rows[1]);
    try testing.expectEqual(@as(i32, 2), ids[path_rows[accepted]]);

    // Immediate EOS after root: accepted stays 0 and next_pending is EOS.
    const ids_root_eos = [_]i32{ 2, 30, 30, 99, 99 };
    const parents_root_eos = [_]i32{ -1, 0, 1, 2, 1 };
    const toks_root_eos = [_]i32{ 10, 2, 30, 40, 50 };
    const accepted0 = walkTree(&parents_root_eos, &toks_root_eos, &ids_root_eos, &eos, &path_rows);
    try testing.expectEqual(@as(u32, 0), accepted0);
    try testing.expectEqual(@as(u32, 0), path_rows[0]);
    try testing.expectEqual(@as(i32, 2), ids_root_eos[path_rows[accepted0]]);
}
