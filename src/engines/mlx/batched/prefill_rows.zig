//! Batched prefill (qwen4_exp): prompts admitted together forward as one (`Trunk.forwardQwen4PrefillRows`). Each slot's
//! prefill runs as usual until its chunk loop, where it arrives here and the scheduler prefills the next slot; the last
//! arrival runs the joint forwards (chunk spans, each checkpoint, tail spans), and every prefill then reads its own
//! rows (`Row.take`) and checkpoint (`Row.takeCheckpoint`) in place of forwarding. Until it runs, a request that
//! arrived meanwhile joins it from `pending` (the scheduler's `BatchRun.recruit`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const modules = @import("../modules/call.zig");
const intree = @import("../plugin/intree.zig");
const plugin_driver = @import("../plugin/driver.zig");
const plugin_config = @import("../plugin/config.zig");
const abi = @import("../../../abi/plugin.zig");
const checkpoint = @import("../ssm/checkpoint.zig");
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const GroupInterleave = @import("../forward_ctx.zig").GroupInterleave;
const Transformer = @import("../transformer.zig").Transformer;
const MAX_BATCH_ROWS = @import("layered.zig").MAX_BATCH_ROWS;
const Slot = @import("../slot.zig").Slot;
const slotUncachedTail = @import("server_root").mlx_scheduler.interleave.slotUncachedTail;

/// The most uncached tokens a slot brings to a group: one prefill chunk.
pub const GROUP_MAX_TAIL: usize = 2048;
/// The most uncached tokens one joint forward carries across all rows: keeps activation memory and the live
/// decoders' stall bounded at about one prefill chunk. A burst past it prefills as successive waves (`tickAdmitCap`).
pub const GROUP_MAX_TOKENS: usize = 8192;
/// The fewest rows that forward as one: a pair prefills one by one, so its first row decodes (and warms its MTP head)
/// while the second prefills, which is worth more than one shared forward.
pub const GROUP_MIN_ROWS: usize = 3;

pub const Fact = struct { model: usize, eligible: bool, tail: usize = 0 };

/// What the grouping reads off a slot: a text-only prompt of a trunk that forwards several slots as
/// one (an in-tree qwen4_exp, or a plugin declaring `Caps.batches_prefill`), whose spec wiring forwards
/// nothing of its own.
pub fn factOf(slot: *Slot, no_batched_decode: bool) Fact {
    const xfm = slot.model.transformer orelse return .{ .model = 0, .eligible = false };
    const tail = slotUncachedTail(slot);
    const eligible = !no_batched_decode and (intree.inner(xfm) != null or pluginBatchesPrefill(xfm)) and !slot.warm and !slot.ctx.glp and
        slot.vision_embeddings == null and slot.mrope_pos == null and slot.media.len == 0 and
        !slot.prompt_logprobs and slot.speech == null and slot.dflash == null and
        !(slot.enable_drafter and slot.drafter != null) and tail <= GROUP_MAX_TAIL;
    return .{ .model = @intFromPtr(slot.model), .eligible = eligible, .tail = tail };
}

/// Whether `xfm` serves several slots' prompt spans as one forward: a plugin that declares it
/// (`Caps.batches_prefill`) and provides the call (`ModelTable.forward_group`).
fn pluginBatchesPrefill(xfm: *Transformer) bool {
    const pb = xfm.config.plugin orelse return false;
    if (!pb.parsed.caps.batches_prefill) return false;
    // A distributed peer's forwards go through the dist paths, never the group call.
    if (xfm.plugin) |b| if (b.dist_peer != null) return false;
    // A folds_prompt_tail plugin forwards the last chunk and final span in one call, which
    // the joint row spans cannot represent (Row.take would reject the merged span).
    if (xfm.foldsPromptTail()) return false;
    return pb.table.forwardGroupOf() != null;
}

/// Which machinery a joint forward uses for `xfm`: the plugin's `forward_group`, the in-tree
/// trunk's rows forward, or neither (the group must not have formed). Factored out so the
/// dispatch itself is unit-testable — an adapted built-in binding (qwen4_exp's shape: plugin
/// config set, no group hook) must land on trunk, never on the plugin path.
const GroupKind = enum { plugin, trunk, unsupported };

fn groupKind(xfm: *Transformer) GroupKind {
    if (pluginBatchesPrefill(xfm)) return .plugin;
    if (intree.inner(xfm) != null) return .trunk;
    return .unsupported;
}

/// Only the resident in-tree trunk can yield a joint forward to a nested decode.
pub fn canInterleave(slot: *Slot) bool {
    const xfm = slot.model.transformer orelse return false;
    const t = intree.inner(xfm) orelse return false;
    return !pluginBatchesPrefill(xfm) and !t.hasStreamedExperts() and t.dist_peer == null and
        t.tp == null and t.outside == null and lateLayout(&t.config, t.moe_layers);
}

fn lateLayout(cfg: *const @import("../../../sdk/config/model.zig").ModelConfig, layers: []const @import("../layer_weights.zig").MoeLayerWeights) bool {
    if (cfg.hidden_size != 2048 or cfg.num_experts != 256 or cfg.num_experts_per_tok != 8 or
        cfg.moe_intermediate_size != 512 or cfg.hidden_act != .silu or cfg.swiglu_limit > 0 or layers.len == 0) return false;
    if (@import("../../../sdk/blocks/linear/prefill_dq_gemm.zig").f16PrefillEnabled()) return false;
    if (!@import("../../../sdk/blocks/mlp/fused_activations.zig").swigluFusedEnabled()) return false;
    // The extra forward only pays for itself when the remaining rows can reuse the SIMD tiles.
    for (layers) |*layer| switch (layer.mlp) {
        .moe => |*mw| if (!@import("../../../sdk/blocks/moe/gather_qmm_simd.zig").supportsWeights(mw)) return false,
        .dense => return false,
    };
    return true;
}

/// `order` = the group first (the eligible slots of the first eligible one's model, at most `MAX_BATCH_ROWS` and
/// bounded by `GROUP_MAX_TOKENS`), then the rest, each in its own order. Returns the group's size: a lone eligible
/// slot opens a group later arrivals join.
pub fn groupOrder(facts: []const Fact, order: []usize) usize {
    for (order[0..facts.len], 0..) |*o, i| o.* = i;
    const lead = for (facts) |f| {
        if (f.eligible) break f.model;
    } else return 0;
    var n: usize = 0;
    var tokens: usize = 0;
    for (facts, 0..) |f, i| if (f.eligible and f.model == lead and n < MAX_BATCH_ROWS and (n < GROUP_MIN_ROWS or tokens + f.tail <= GROUP_MAX_TOKENS)) {
        order[n] = i;
        n += 1;
        tokens += f.tail;
    };
    var k = n;
    for (facts, 0..) |_, i| if (std.mem.indexOfScalar(usize, order[0..n], i) == null) {
        order[k] = i;
        k += 1;
    };
    return n;
}

const Span = struct {
    len: usize = 0,
    logits: mlx.mlx_array = .{ .ctx = null },
    last: mlx.mlx_array = .{ .ctx = null },
    all: mlx.mlx_array = .{ .ctx = null },

    fn deinit(s: *Span) void {
        inline for (.{ s.logits, s.last, s.all }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        s.* = .{};
    }
};

/// One slot's prompt in the group: what it asked for and, after the joint forwards, what they produced.
pub const Row = struct {
    ctx: *ForwardCtx,
    allocator: std.mem.Allocator,
    chunk: []const i32,
    tail: []const i32,
    cp_pos: ?usize,
    spans: [2]Span = .{ .{}, .{} },
    n_spans: usize = 0,
    next: usize = 0,
    checkpoint: ?checkpoint.SSMCheckpoint = null,

    /// The forward `forwardWith` was asked for, read from the joint forward's rows.
    pub fn take(row: *Row, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
        if (row.next >= row.n_spans) return error.PrefilledSpanMismatch;
        const span = &row.spans[row.next];
        if (@as(usize, @intCast(mlx.getShape(token_ids)[1])) != span.len) return error.PrefilledSpanMismatch;
        row.next += 1;
        if (row.next == row.n_spans) ctx.prefilled = null;
        if (ctx.capture_hidden) |t| _ = mlx.mlx_array_set(t, span.last);
        if (ctx.capture_hidden_all) |t| _ = mlx.mlx_array_set(t, span.all);
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out, span.logits));
        return out;
    }

    /// The checkpoint taken between the joint forwards, if it is the one asked for.
    pub fn takeCheckpoint(row: *Row, pos: usize) ?checkpoint.SSMCheckpoint {
        const cp = row.checkpoint orelse return null;
        if (cp.pos != pos) return null;
        row.checkpoint = null;
        return cp;
    }

    fn deinit(row: *Row) void {
        for (&row.spans) |*s| s.deinit();
        if (row.checkpoint) |*cp| cp.deinit(row.allocator);
        row.checkpoint = null;
    }
};

/// The group the scheduler is prefilling now (inference thread only).
pub var active: ?*Group = null;

/// The group `slot` prefills in, if any.
pub fn forSlot(slot: *Slot) ?*Group {
    const g = active orelse return null;
    return if (g.member(slot)) g else null;
}

/// A throwing forward can return before a pending Metal error reaches the latch.
pub fn drainFailure(first: anyerror) anyerror {
    if (!mlx.noGpuBackend()) mlx.drainGpu();
    if (mlx.errorPending()) mlx.checkError() catch |e| {
        return switch (first) {
            error.OutOfMemory, error.MlxFailure => first,
            else => e,
        };
    };
    return first;
}

pub const Group = struct {
    members: []const *Slot,
    /// Prefills the slots after the one arriving (the scheduler's chain).
    rest: *const fn (*anyopaque) void,
    rest_ctx: *anyopaque,
    interleave: ?GroupInterleave = null,
    decode_ns: u64 = 0,
    xfm: *Transformer = undefined,
    rows: [MAX_BATCH_ROWS]Row = undefined,
    n: usize = 0,
    done: bool = false,
    failed: ?anyerror = null,

    pub fn member(g: *const Group, slot: *Slot) bool {
        return std.mem.indexOfScalar(*Slot, g.members, slot) != null;
    }

    /// A prefill whose chunk loop is one chunk (`chunk`, may be empty) and its tail: the remaining slots prefill now,
    /// then `ctx.prefilled` holds this row's forwards (unless it ended up alone).
    pub fn arrive(g: *Group, xfm: *Transformer, allocator: std.mem.Allocator, ctx: *ForwardCtx, chunk: []const i32, tail: []const i32, cp_pos: ?usize) !void {
        if (g.done or g.n == MAX_BATCH_ROWS) return;
        g.xfm = xfm;
        const row = &g.rows[g.n];
        row.* = .{ .ctx = ctx, .allocator = allocator, .chunk = chunk, .tail = tail, .cp_pos = cp_pos };
        g.n += 1;
        g.rest(g.rest_ctx);
        if (!g.done) g.flush();
        if (g.failed) |e| return e;
        if (row.n_spans > 0) ctx.prefilled = row;
    }

    pub fn checkSoloSample(g: *const Group) !void {
        // A split lead samples alone and must own its error before another slot can decode.
        if (g.members.len == 1 and mlx.errorPending()) try mlx.checkError();
    }

    fn flush(g: *Group) void {
        g.done = true;
        if (g.n < 2) return;
        g.joint() catch |e| {
            g.failed = e;
        };
        if (g.failed != null or mlx.errorPending()) g.discardFailed();
    }

    fn discardFailed(g: *Group) void {
        g.failed = drainFailure(g.failed orelse error.MlxError);
        for (g.rows[0..g.n]) |*row| row.deinit();
    }

    fn joint(g: *Group) !void {
        if (groupKind(g.xfm) == .unsupported) return error.PrefillRowsUnsupported;
        for (g.rows[0..g.n]) |*row| try g.xfm.ssmGroupRelease(row.ctx);
        const chunk_tokens = try g.forwardSpans(.chunk);
        // Materialize every row's chunk KV + SSM state in one sync before snapshots and tails.
        if (chunk_tokens > 0) {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (g.rows[0..g.n]) |*row| {
                for (row.ctx.cache.entries) |*entry| {
                    if (!entry.initialized) continue;
                    _ = mlx.mlx_vector_array_append_value(vec, entry.keys);
                    _ = mlx.mlx_vector_array_append_value(vec, entry.values);
                }
                if (row.cp_pos != null) if (row.ctx.ssm_entries) |entries| for (entries) |*e| {
                    if (e.conv_state.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, e.conv_state);
                    if (e.ssm_state.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, e.ssm_state);
                };
            }
            try mlx.check(mlx.mlx_eval(vec));
            try mlx.checkError();
        }
        for (g.rows[0..g.n]) |*row| if (row.cp_pos) |pos| if (row.ctx.ssm_entries) |entries| {
            row.checkpoint = try checkpoint.captureSsmCheckpoint(row.allocator, entries, pos, g.xfm.s);
            if (mlx.errorPending()) return error.MlxError;
        };
        const tail_tokens = try g.forwardSpans(.tail);
        if (tail_tokens > 0) {
            // Materialize all rows' final logits and outputs together so unwinding slots do not sync serially.
            const tvec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(tvec);
            for (g.rows[0..g.n]) |*row| {
                if (row.n_spans == 0) continue;
                const sp = &row.spans[row.n_spans - 1];
                if (sp.logits.ctx != null) _ = mlx.mlx_vector_array_append_value(tvec, sp.logits);
                if (sp.last.ctx != null) _ = mlx.mlx_vector_array_append_value(tvec, sp.last);
                if (sp.all.ctx != null) _ = mlx.mlx_vector_array_append_value(tvec, sp.all);
            }
            try mlx.check(mlx.mlx_eval(tvec));
            try mlx.checkError();
        }
        const Once = struct {
            var logged = false;
        };
        const level_info = !Once.logged;
        Once.logged = true;
        if (level_info) log.info("[batched-prefill] engaged (rows={d} tokens={d})\n", .{ g.n, chunk_tokens + tail_tokens }) else log.debug("[batched-prefill] engaged (rows={d} tokens={d})\n", .{ g.n, chunk_tokens + tail_tokens });
    }

    fn chunkHook(g: *const Group, chunk_rows: usize) ?GroupInterleave {
        // A cached row can have only a tail. A held slot never arrives at all.
        return if (g.n == g.members.len and chunk_rows >= 2) g.interleave else null;
    }

    /// One joint forward over every row's chunk (or tail) span; returns the tokens it forwarded.
    fn forwardSpans(g: *Group, which: enum { chunk, tail }) !usize {
        var tokens: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        var ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
        var spans: [MAX_BATCH_ROWS]*Span = undefined;
        var m: usize = 0;
        var total: usize = 0;
        defer for (tokens[0..m], ctxs[0..m]) |a, ctx| {
            _ = mlx.mlx_array_free(a);
            ctx.capture_hidden = null;
            ctx.capture_hidden_all = null;
        };
        for (g.rows[0..g.n]) |*row| {
            const ids = if (which == .chunk) row.chunk else row.tail;
            if (ids.len == 0) continue;
            const span = &row.spans[row.n_spans];
            span.* = .{ .len = ids.len, .last = mlx.mlx_array_new(), .all = mlx.mlx_array_new() };
            row.n_spans += 1;
            tokens[m] = mlx.mlx_array_new_data(@ptrCast(ids.ptr), &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
            ctxs[m] = row.ctx;
            spans[m] = span;
            row.ctx.capture_hidden = &span.last;
            row.ctx.capture_hidden_all = &span.all;
            m += 1;
            total += ids.len;
        }
        if (m == 0) return 0;
        var out: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        switch (groupKind(g.xfm)) {
            .plugin => try plugin_driver.forwardPrefillGroup(g.xfm, ctxs[0..m], tokens[0..m], out[0..m]),
            .trunk => {
                const t = intree.inner(g.xfm) orelse return error.PrefillRowsUnsupported;
                const prev = ctxs[0].group_interleave;
                defer ctxs[0].group_interleave = prev;
                ctxs[0].group_interleave = if (which == .chunk) g.chunkHook(m) else null;
                try modules.call("qwen4_prefill_rows", .{ t, tokens[0..m], ctxs[0..m], out[0..m] });
            },
            .unsupported => return error.PrefillRowsUnsupported,
        }
        for (spans[0..m], out[0..m]) |span, logits| span.logits = logits;
        return total;
    }

    pub fn deinit(g: *Group) void {
        for (g.rows[0..g.n]) |*row| row.deinit();
    }
};

// ── tests ──

const testing = std.testing;

test "pluginBatchesPrefill: cap and hook together, neither alone (the qwen4_exp routing regression)" {
    const dummy = struct {
        fn group(_: *anyopaque, _: [*]const abi.Forward, _: [*]abi.ForwardOut, _: u32) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(.unsupported, "unused");
        }
    };
    var xfm: Transformer = undefined;
    xfm.plugin = null;
    var with_group: abi.ModelTable = undefined;
    with_group.size = @sizeOf(abi.ModelTable);
    with_group.name = abi.Str.of("toy");
    with_group.forward_group = &dummy.group;
    var without_group: abi.ModelTable = undefined;
    without_group.size = @sizeOf(abi.ModelTable);
    without_group.name = abi.Str.of("toy");
    without_group.forward_group = null;
    var binding: plugin_config.Binding = .{ .table = &with_group, .parsed = .{} };
    xfm.config = .{ .plugin = &binding };
    // Hook without the cap: no.
    try testing.expect(!pluginBatchesPrefill(&xfm));
    binding.parsed.caps.batches_prefill = true;
    try testing.expect(pluginBatchesPrefill(&xfm));
    // Cap without the hook (an adapted built-in table, qwen4_exp's shape): no — its rows must
    // take the in-tree trunk path in forwardSpans, never forwardPrefillGroup.
    binding.table = &without_group;
    try testing.expect(!pluginBatchesPrefill(&xfm));
    binding.table = &with_group;
    // folds_prompt_tail never groups when the device can fold (servedCaps needs the bound
    // plugin set; foldsPromptTail also gates on NAX verify availability, so pin the wiring
    // conditionally rather than assuming this host folds).
    var bound2: plugin_driver.Bound = undefined;
    bound2.table = &with_group;
    bound2.dist_peer = null;
    xfm.plugin = &bound2;
    try testing.expectEqual(!xfm.foldsPromptTail(), pluginBatchesPrefill(&xfm));
    binding.parsed.caps.folds_prompt_tail = true;
    try testing.expectEqual(!xfm.foldsPromptTail(), pluginBatchesPrefill(&xfm));
    binding.parsed.caps.folds_prompt_tail = false;
    binding.parsed.caps.batches_prefill = false;
    try testing.expect(!pluginBatchesPrefill(&xfm));
}

test "groupKind: an adapted binding without the hook is never dispatched to the plugin path" {
    const dummy = struct {
        fn group(_: *anyopaque, _: [*]const abi.Forward, _: [*]abi.ForwardOut, _: u32) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(.unsupported, "unused");
        }
    };
    var xfm: Transformer = undefined;
    xfm.plugin = null;
    var with_group: abi.ModelTable = undefined;
    with_group.size = @sizeOf(abi.ModelTable);
    with_group.name = abi.Str.of("toy");
    with_group.forward_group = &dummy.group;
    var without_group: abi.ModelTable = undefined;
    without_group.size = @sizeOf(abi.ModelTable);
    without_group.name = abi.Str.of("toy");
    without_group.forward_group = null;
    var binding: plugin_config.Binding = .{ .table = &without_group, .parsed = .{} };
    xfm.config = .{ .plugin = &binding };
    // qwen4_exp's shape on a transformer with no in-tree trunk wired in this fixture:
    // dispatch must not choose the plugin path (and with no trunk it is unsupported, loudly).
    try testing.expectEqual(GroupKind.unsupported, groupKind(&xfm));
    try testing.expect(!pluginBatchesPrefill(&xfm));
    binding.table = &with_group;
    binding.parsed.caps.batches_prefill = true;
    try testing.expectEqual(GroupKind.plugin, groupKind(&xfm));
    // A distributed peer never groups, hook and cap notwithstanding.
    var bound: plugin_driver.Bound = undefined;
    bound.table = &with_group;
    bound.dist_peer = @ptrFromInt(16);
    xfm.plugin = &bound;
    try testing.expectEqual(GroupKind.unsupported, groupKind(&xfm));
    try testing.expect(!pluginBatchesPrefill(&xfm));
}

test "groupOrder: the first eligible slot's model leads, others keep their order, a lone eligible slot leads alone" {
    var order: [6]usize = undefined;
    const mixed = [_]Fact{
        .{ .model = 1, .eligible = false },
        .{ .model = 2, .eligible = true },
        .{ .model = 3, .eligible = true },
        .{ .model = 2, .eligible = true },
        .{ .model = 2, .eligible = false },
        .{ .model = 2, .eligible = true },
    };
    try testing.expectEqual(@as(usize, 3), groupOrder(&mixed, &order));
    try testing.expectEqualSlices(usize, &.{ 1, 3, 5, 0, 2, 4 }, &order);
    const lone = [_]Fact{ .{ .model = 1, .eligible = true }, .{ .model = 2, .eligible = true }, .{ .model = 3, .eligible = false } };
    try testing.expectEqual(@as(usize, 1), groupOrder(&lone, order[0..3]));
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, order[0..3]);
    const late = [_]Fact{ .{ .model = 1, .eligible = false }, .{ .model = 2, .eligible = true } };
    try testing.expectEqual(@as(usize, 1), groupOrder(&late, order[0..2]));
    try testing.expectEqualSlices(usize, &.{ 1, 0 }, order[0..2]);
    const none = [_]Fact{.{ .model = 1, .eligible = false }};
    try testing.expectEqual(@as(usize, 0), groupOrder(&none, order[0..1]));
    var many: [MAX_BATCH_ROWS + 2]Fact = @splat(.{ .model = 7, .eligible = true });
    var wide: [MAX_BATCH_ROWS + 2]usize = undefined;
    try testing.expectEqual(@as(usize, MAX_BATCH_ROWS), groupOrder(&many, &wide));
    for (wide, 0..) |o, i| try testing.expectEqual(i, o);
    many[0].eligible = false;
    try testing.expectEqual(@as(usize, MAX_BATCH_ROWS), groupOrder(&many, &wide));
    try testing.expectEqual(@as(usize, 0), wide[MAX_BATCH_ROWS]);

    // Total token budget bounds long-tail groups while letting up to MAX_BATCH_ROWS short suffixes join.
    var long_tails: [MAX_BATCH_ROWS]Fact = @splat(.{ .model = 9, .eligible = true, .tail = GROUP_MAX_TAIL });
    var long_ord: [MAX_BATCH_ROWS]usize = undefined;
    try testing.expectEqual(@as(usize, GROUP_MAX_TOKENS / GROUP_MAX_TAIL), groupOrder(&long_tails, &long_ord));
    var burst: [16]Fact = @splat(.{ .model = 9, .eligible = true, .tail = 900 });
    var burst_ord: [16]usize = undefined;
    try testing.expectEqual(@as(usize, GROUP_MAX_TOKENS / 900), groupOrder(&burst, &burst_ord));
    var short_tails: [MAX_BATCH_ROWS]Fact = @splat(.{ .model = 9, .eligible = true, .tail = 64 });
    var short_ord: [MAX_BATCH_ROWS]usize = undefined;
    try testing.expectEqual(@as(usize, MAX_BATCH_ROWS), groupOrder(&short_tails, &short_ord));
}

test "late prefill: a split lead reports errors from its final sample before publication" {
    const Stub = struct {
        fn noop(_: *anyopaque) void {}
    };
    defer mlx.resetFaultChunkForTest();
    var members: [2]*Slot = undefined;
    var group = Group{ .members = members[0..1], .rest = Stub.noop, .rest_ctx = &members };
    try group.checkSoloSample();
    mlx.latchErrorForTest("failed sample");
    try std.testing.expectError(error.MlxFailure, group.checkSoloSample());
    try std.testing.expect(!mlx.errorPending());
    group.members = &members;
    group.failed = error.QsaHistoryGap;
    mlx.latchErrorForTest("unrelated");
    try group.checkSoloSample();
    try std.testing.expect(mlx.takeErrorIf("unrelated"));
}

test "late prefill: the split needs affine4 on every routed expert bank" {
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var g = @import("../../../mlx/ops.zig").Graph.init(std.testing.allocator, cpu);
    defer g.deinit();
    const precision = @import("../../../sdk/blocks/linear/prefill_dq_gemm.zig");
    const saved = precision.f16_prefill_override;
    defer precision.f16_prefill_override = saved;
    precision.f16_prefill_override = false;
    var cfg = @import("../../../sdk/config/model.zig").ModelConfig{
        .hidden_size = 2048,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .quant_bits = 4,
        .hidden_act = .silu,
    };
    var layers: [2]@import("../layer_weights.zig").MoeLayerWeights = undefined;
    for (&layers) |*layer| {
        layer.mlp = .{ .moe = undefined };
        const mw = &layer.mlp.moe;
        mw.bank_views = .{ .gate = undefined, .up = undefined, .down = undefined };
        mw.gate_expert_scale = .{};
        mw.up_expert_scale = .{};
        mw.switch_gate_w = try g.zeros(&.{ 256, 512, 256 }, .uint32);
        mw.switch_gate_s = try g.zeros(&.{ 256, 512, 32 }, .bfloat16);
        mw.switch_gate_b = mw.switch_gate_s;
        mw.switch_up_w = mw.switch_gate_w;
        mw.switch_up_s = mw.switch_gate_s;
        mw.switch_up_b = mw.switch_gate_b;
        mw.switch_down_w = try g.zeros(&.{ 256, 2048, 64 }, .uint32);
        mw.switch_down_s = try g.zeros(&.{ 256, 2048, 8 }, .bfloat16);
        mw.switch_down_b = mw.switch_down_s;
    }
    try std.testing.expect(lateLayout(&cfg, &layers));
    const act = @import("../../../sdk/blocks/mlp/fused_activations.zig");
    const fused = act.swiglu_fused_override;
    defer act.swiglu_fused_override = fused;
    act.swiglu_fused_override = false;
    try std.testing.expect(!lateLayout(&cfg, &layers));
    act.swiglu_fused_override = true;
    const views = layers[1].mlp.moe.bank_views;
    layers[1].mlp.moe.bank_views = null;
    try std.testing.expect(!lateLayout(&cfg, &layers));
    layers[1].mlp.moe.bank_views = views;
    cfg.swiglu_limit = 7.0;
    try std.testing.expect(!lateLayout(&cfg, &layers));
    cfg.swiglu_limit = 0.0;
    // The pack default may differ from the actual expert tensors.
    cfg.quant_bits = 8;
    try std.testing.expect(lateLayout(&cfg, &layers));
    const bank = &layers[1].mlp.moe;
    const original = bank.*;
    for ([_]c_int{ 2, 3, 4, 5, 6, 8 }) |bits| {
        for ([_]c_int{ 32, 64, 128 }) |gs| {
            bank.switch_gate_w = try g.zeros(&.{ 256, 512, 64 * bits }, .uint32);
            bank.switch_gate_s = try g.zeros(&.{ 256, 512, @divExact(2048, gs) }, .bfloat16);
            bank.switch_gate_b = bank.switch_gate_s;
            try std.testing.expectEqual(bits == 4 and gs == 64, lateLayout(&cfg, &layers));
        }
    }
    bank.* = original;
    cfg.quant_bits = 4;
    precision.f16_prefill_override = true;
    try std.testing.expect(!lateLayout(&cfg, &layers));
    precision.f16_prefill_override = false;
    layers[1].mlp.moe.switch_down_w = try g.zeros(&.{ 256, 2048, 128 }, .uint32);
    try std.testing.expect(!lateLayout(&cfg, &layers));
}

test "late prefill: a tail-only row still belongs to the group" {
    const Stub = struct {
        fn noop(_: *anyopaque) void {}
    };
    var members: [6]*Slot = undefined;
    var group = Group{ .members = &members, .rest = Stub.noop, .rest_ctx = &members, .n = members.len };
    try std.testing.expect(group.chunkHook(5) == null);
    group.interleave = .{ .tick = .{ .ctx = &members, .call = Stub.noop }, .percent = 50 };
    try std.testing.expect(group.chunkHook(6) != null);
    try std.testing.expect(group.chunkHook(5) != null);
    try std.testing.expect(group.chunkHook(1) == null);
    group.n -= 1;
    try std.testing.expect(group.chunkHook(5) == null);
}

test "Row.take: spans in order, captures filled, a wrong width refused, the ctx released after the last" {
    var ctx: ForwardCtx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var row: Row = .{ .ctx = &ctx, .allocator = testing.allocator, .chunk = &.{}, .tail = &.{}, .cp_pos = null };
    defer row.deinit();
    const vals = [_]f32{ 1, 2, 3 };
    for (&row.spans, [_]usize{ 5, 2 }) |*span, len| {
        span.* = .{
            .len = len,
            .logits = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
            .last = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
            .all = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
        };
    }
    row.n_spans = 2;
    ctx.prefilled = &row;
    var ids5: [5]i32 = @splat(1);
    const a5 = mlx.mlx_array_new_data(@ptrCast(&ids5), &[_]c_int{ 1, 5 }, 2, .int32);
    defer _ = mlx.mlx_array_free(a5);
    const a2 = mlx.mlx_array_new_data(@ptrCast(&ids5), &[_]c_int{ 1, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(a2);
    try testing.expectError(error.PrefilledSpanMismatch, row.take(&ctx, a2));
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    ctx.capture_hidden_all = &all;
    const l0 = try row.take(&ctx, a5);
    _ = mlx.mlx_array_free(l0);
    try testing.expect(all.ctx != null and mlx.mlx_array_size(all) == 3);
    try testing.expect(ctx.prefilled != null);
    ctx.capture_hidden_all = null;
    const l1 = try row.take(&ctx, a2);
    _ = mlx.mlx_array_free(l1);
    try testing.expect(ctx.prefilled == null);
    try testing.expectError(error.PrefilledSpanMismatch, row.take(&ctx, a2));
}

test "a failed prefill group consumes its latch before tails and the next decode" {
    const proof = @import("../plugin/proof.zig");
    const Fault = struct {
        var single: @FieldType(abi.ModelTable, "forward") = undefined;
        var calls: usize = 0;
        const At = enum { chunk, refuse, snapshot, chunk_eval, tail_eval };
        const oom = "[METAL] Command buffer execution failed: Insufficient Memory.";
        var at: At = .chunk;
        var snapshots: usize = 0;
        // Only the checkpoint uses the row allocator. Latch between its forward and the next row.
        fn alloc(_: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            snapshots += 1;
            mlx.latchErrorForTest(oom);
            return testing.allocator.rawAlloc(len, alignment, ret_addr);
        }
        fn rest(_: *anyopaque) void {}
        fn forward(m: *anyopaque, fs: [*]const abi.Forward, out: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
            calls += 1;
            for (fs[0..n], 0..) |*f, i| {
                const v = single(m, f, &out[i]);
                if (!v.isOk()) return v;
            }
            if (at == .chunk or at == .refuse) mlx.latchErrorForTest(oom);
            return if (at == .refuse) abi.Verdict.refuse(.failed, "group failed") else abi.Verdict.ok;
        }
    };
    var served: proof.Served = undefined;
    try served.open(.{}, 0x5c4e);
    defer served.close();
    var table = served.xfm.plugin.?.table.*;
    Fault.single = table.forward;
    table.forward_group = &Fault.forward;
    served.xfm.plugin.?.table = &table;
    served.xfm.config.plugin.?.table = &table;
    served.xfm.config.plugin.?.parsed.caps.batches_prefill = true;
    var vtable = testing.allocator.vtable.*;
    vtable.alloc = &Fault.alloc;
    const alloc = std.mem.Allocator{ .ptr = testing.allocator.ptr, .vtable = &vtable };
    for (std.enums.values(Fault.At)) |at| {
        var entries: [2]@import("../ssm/entry.zig").SSMCacheEntry = @splat(.{ .conv_state = .{}, .ssm_state = .{}, .initialized = false });
        var slots: [2]proof.Slot = undefined;
        var g: Group = .{ .xfm = &served.xfm, .members = &.{}, .rest_ctx = &slots, .rest = Fault.rest };
        defer for (slots[0..g.n]) |*slot| slot.deinit();
        defer g.deinit();
        for (&slots) |*slot| {
            try slot.init(served.layers);
            slot.ctx.prefill = true;
            slot.ctx.ssm_entries = entries[g.n..][0..1];
            g.rows[g.n] = .{ .ctx = &slot.ctx, .allocator = if (at == .tail_eval) testing.allocator else alloc, .chunk = &.{ 1, 2 }, .tail = &.{3}, .cp_pos = 2 };
            g.n += 1;
        }
        mlx.resetFaultChunkForTest();
        defer mlx.resetFaultChunkForTest();
        if (at == .chunk_eval or at == .tail_eval) mlx.fault_chunk.get().at = if (at == .chunk_eval) 1 else 2;
        Fault.calls = 0;
        Fault.at = at;
        Fault.snapshots = 0;
        g.flush();
        if (at != .tail_eval) try testing.expectEqual(@as(usize, @intFromBool(at == .snapshot)), Fault.snapshots);
        try testing.expectEqual(@as(usize, if (at == .tail_eval) 2 else 1), Fault.calls);
        try testing.expectEqual(@as(?anyerror, error.OutOfMemory), g.failed);
        try mlx.checkErrorDecode();
    }
}

test "prefill rows drain a later callback without replacing the classified failure" {
    const Stub = struct {
        fn rest(_: *anyopaque) void {}
    };
    var marker: u8 = 0;
    var group = Group{ .members = &.{}, .rest_ctx = &marker, .rest = Stub.rest, .failed = error.OutOfMemory };
    mlx.resetFaultChunkForTest();
    defer mlx.resetFaultChunkForTest();
    mlx.latchErrorForTest("[slice_update] Invalid slice sizes.");
    group.discardFailed();
    try testing.expectEqual(@as(?anyerror, error.OutOfMemory), group.failed);
    try mlx.checkErrorDecode();
}

test "a failed prefill group owns the error reported at GPU synchronization" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const Stub = struct {
        fn rest(_: *anyopaque) void {}
    };
    var marker: u8 = 0;
    var group = Group{ .members = &.{}, .rest_ctx = &marker, .rest = Stub.rest, .failed = error.MlxError };
    mlx.resetFaultChunkForTest();
    defer mlx.resetFaultChunkForTest();
    mlx.armLatchingFaultWithForTest(1, "[METAL] Command buffer execution failed: Insufficient Memory.");
    defer mlx.armLatchingFaultForTest(0);
    group.discardFailed();
    try testing.expect(mlx.latchingFaultFiredForTest());
    try testing.expectEqual(@as(?anyerror, error.OutOfMemory), group.failed);
    try mlx.checkErrorDecode();
}
