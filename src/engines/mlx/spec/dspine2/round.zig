//! DSpine2 round runner: build the draft graph inputs from the per-request tap
//! context + target caches, run `graph.draft`, then verify the 7 drafts through
//! the standard verify machinery (`dflash.dspine2Verify`).

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const log = @import("../../../../sdk/util/log.zig");
const io_util = @import("../../../../sdk/util/io_util.zig");
const graph = @import("graph.zig");
const model_mod = @import("model.zig");
const taps = @import("taps.zig");
const dflash_mod = @import("../dflash.zig");
const dr = @import("../drafter.zig");
const verify_mod = @import("../verify.zig");
const trace_mod = @import("../mtp/trace.zig");
const plugin_driver = @import("../../plugin/driver.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Generator = @import("../../generate/generator.zig").Generator;
const DrafterStepResult = dr.DrafterStepResult;
const Dspine2Model = model_mod.Dspine2Model;
const Dspine2TapCtx = taps.Dspine2TapCtx;

/// One draft round: build inputs, run the coarse draft graph, verify `[t1, d0..d6]`.
pub fn nextDspine2(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    // The budget's last token is the previous verify's: emit it without a round.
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
    if (self.done) return null;
    if (verify_mod.specDecodeUnsupported(self.sampling, self.logprobs_n)) return error.SpecDecodeUnsupported;
    if (self.completion_tokens >= self.max_tokens) {
        self.done = true;
        self.finish_reason = "length";
        return null;
    }
    const plain_step = struct {
        fn run(g: *Generator, alloc: std.mem.Allocator) !?DrafterStepResult {
            const tok_opt = try g.next(alloc);
            if (tok_opt == null) return null;
            const tokens = try alloc.alloc(u32, 1);
            tokens[0] = tok_opt.?;
            return DrafterStepResult{ .tokens = tokens, .accepted_tokens = 0 };
        }
    }.run;
    if (self.spec_disabled_runtime) return try plain_step(self, allocator);

    const model = self.dspine2 orelse return error.Dspine2NotBound;
    const xfm = self.xfm;
    const s = xfm.s;
    const moe_path = xfm.moe_layers != null or plugin_driver.positionsOf(xfm) == .gdn;
    const hybrid_path = plugin_driver.positionsOf(xfm) == .hybrid;
    const anchor_pos: usize = if (moe_path or hybrid_path) self.ctx.moe_seq_offset.* else self.ctx.cache.step;
    const kv_step_snap = self.ctx.cache.step;
    const tap_ctx: *Dspine2TapCtx = if (self.dspine2_ctx) |*t| t else return error.Dspine2TapMissing;
    if (tap_ctx.committed_len != anchor_pos) {
        // The prefill tap capture did not reach this request (e.g. a batched
        // prefill path that does not run the trunk capture): a plain step keeps
        // the request correct; the next round would still need a fresh tap.
        log.warn("[dspine2] tap state at {d} lags anchor {d}; plain step\n", .{ tap_ctx.committed_len, anchor_pos });
        return try plain_step(self, allocator);
    }
    if (try self.checkStop()) return null;

    const t1: u32 = self.next_token_id;
    const m: u32 = if (model.block_size > 1) model.block_size - 1 else 7;
    const serial = self.sampling.keyed and self.sampling.temperature > 0.01 and self.sampling.seed != null;
    const stochastic = self.sampling.temperature > 0.01 and !serial;
    const tracing = trace_mod.dflashTraceEnabled();
    var ph: io_util.Stopwatch = if (tracing) io_util.Stopwatch.init(self.timer.io) else undefined;
    const kv_watch = io_util.Stopwatch.init(self.timer.io);

    var built = try buildInputs(allocator, model, tap_ctx, self, anchor_pos, s);
    defer built.deinit(allocator);
    if (tracing) {
        self.dflash_trace.add(.assist, ph.read());
        ph.reset();
    }

    var out = try graph.draft(allocator, s, &model.pack, built.inp);
    defer {
        _ = mlx.mlx_array_free(out.h_raw);
        _ = mlx.mlx_array_free(out.cand);
    }
    var draft_ns: u64 = 0;
    const t_build: u64 = if (tracing) ph.read() else 0;
    if (tracing) ph.reset();
    if (tracing) {
        // Stage split of the lazy draft graph: building the lazy graph is
        // CPU/FFI work; the evals are the dispatch + GPU work.
        try mlx.check(mlx.mlx_array_eval(out.h_raw));
        const t_backbone = ph.read();
        ph.reset();
        try mlx.check(mlx.mlx_array_eval(out.cand));
        const t_short = ph.read();
        ph.reset();
        try mlx.check(mlx.mlx_array_eval(out.tokens));
        const t_tail = ph.read();
        ph.reset();
        draft_ns = t_build + t_backbone + t_short + t_tail;
        log.info("  [dspine2-trace] draft_ms build={d:.2} backbone={d:.2} shortlist={d:.2} tail={d:.2} ops backbone={d} tail={d} total={d}\n", .{
            @as(f64, @floatFromInt(t_build)) / 1e6,
            @as(f64, @floatFromInt(t_backbone)) / 1e6,
            @as(f64, @floatFromInt(t_short)) / 1e6,
            @as(f64, @floatFromInt(t_tail)) / 1e6,
            out.n_ops_backbone,
            out.n_ops - out.n_ops_backbone,
            out.n_ops,
        });
    } else try mlx.check(mlx.mlx_array_eval(out.tokens));
    const tshape = mlx.getShape(out.tokens);
    if (tshape.len != 2 or tshape[0] != 1 or tshape[1] != @as(c_int, @intCast(m))) {
        _ = mlx.mlx_array_free(out.tokens);
        return error.Dspine2DraftShape;
    }
    const tdata = mlx.mlx_array_data_int32(out.tokens) orelse {
        _ = mlx.mlx_array_free(out.tokens);
        return error.MlxArrayDataNull;
    };
    var draft_host: [16]i32 = undefined;
    for (0..@intCast(m)) |i| draft_host[i] = tdata[i];
    _ = mlx.mlx_array_free(out.tokens);
    out.tokens = .{ .ctx = null };
    if (tracing) self.dflash_trace.add(.head, draft_ns);

    // The draft ids array for the verify forward `[1, m]` i32.
    const draft_ids = mlx.mlx_array_new_data(&draft_host, &[_]c_int{ 1, @intCast(m) }, 2, .int32);
    defer _ = mlx.mlx_array_free(draft_ids);

    // Draft inputs are no longer needed once the draft outputs are evaluated.
    built.deinit(allocator);

    return try dflash_mod.dspine2Verify(self, allocator, .{
        .t1 = t1,
        .m = m,
        .m_draft = m,
        .anchor_pos = anchor_pos,
        .kv_step_snap = kv_step_snap,
        .serial = serial,
        .stochastic = stochastic,
        .tracing = tracing,
        .ph = &ph,
        .watch = kv_watch,
        .draft_ids = draft_ids,
        .sel_path = null,
        .draft_q = .{ .ctx = null },
    });
}

/// `graph.Inputs` plus the transient handles this module created for it.
pub const Built = struct {
    inp: graph.Inputs,
    owned: std.ArrayList(A) = .empty,
    freed: bool = false,

    fn track(self: *Built, allocator: std.mem.Allocator, x: A) !A {
        errdefer _ = mlx.mlx_array_free(x);
        try self.owned.append(allocator, x);
        return x;
    }

    pub fn deinit(self: *Built, allocator: std.mem.Allocator) void {
        if (self.freed) return;
        self.freed = true;
        for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
        self.owned.deinit(allocator);
        self.owned = .empty;
    }
};

fn boolArr(ptr: *const anyopaque, shape: []const c_int) A {
    return mlx.mlx_array_new_data(ptr, shape.ptr, @intCast(shape.len), .bool_);
}

fn i32Arr(ptr: *const anyopaque, shape: []const c_int) A {
    return mlx.mlx_array_new_data(ptr, shape.ptr, @intCast(shape.len), .int32);
}

fn buildInputs(
    allocator: std.mem.Allocator,
    model: *const Dspine2Model,
    tap: *const Dspine2TapCtx,
    gen: *const Generator,
    anchor_pos: usize,
    s: S,
) !Built {
    if (tap.h_last.ctx == null) return error.Dspine2TapShape;
    for (tap.aux_last) |a| if (a.ctx == null) return error.Dspine2TapShape;
    for (tap.bnd_x) |a| if (a.ctx == null) return error.Dspine2TapShape;

    var self = Built{ .inp = undefined, .owned = .empty };
    errdefer self.deinit(allocator);
    const dbg = std.c.getenv("DSPINE2_GROUP_DEBUG") != null;

    // anc_tok [1] i32, anc_pos [1] i32, valid_prev [1] bool.
    const anc_tok_v: i32 = @intCast(gen.next_token_id);
    const anc_tok = try self.track(allocator, i32Arr(&anc_tok_v, &[_]c_int{1}));
    const anc_pos_delta: i64 = if (gen.ctx.mrope_pos != null) gen.ctx.mrope_delta else 0;
    const anc_pos_i: i64 = @as(i64, @intCast(anchor_pos)) + anc_pos_delta;
    const anc_pos_v: i32 = @intCast(anc_pos_i);
    const anc_pos_a = try self.track(allocator, i32Arr(&anc_pos_v, &[_]c_int{1}));
    const vp_v: bool = anchor_pos > 0;
    const valid_prev = try self.track(allocator, boolArr(&vp_v, &[_]c_int{1}));

    // aux_prev [1,5,H]: stack of the 5 aux_last taps along axis 1.
    const aux_prev: A = blk: {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (tap.aux_last) |a| _ = mlx.mlx_vector_array_append_value(vec, a);
        var cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
        break :blk try self.track(allocator, cat);
    };

    // qsa_k/v[l] [L_c,2,256], qsa_sel[l] [1,2048] i32, qsa_cnt[l] [1] i32.
    var qsa_k: [5]A = undefined;
    var qsa_v: [5]A = undefined;
    var qsa_sel: [5]A = undefined;
    var qsa_cnt: [5]A = undefined;
    for (0..5) |l| {
        const layer = model.qsa_layers[l];
        var dv = try gen.ctx.cache.denseView(layer, s);
        defer dv.deinit();
        const ksh = mlx.getShape(dv.k);
        const vsh = mlx.getShape(dv.v);
        if (ksh.len != 4 or vsh.len != 4 or ksh[0] != 1 or vsh[0] != 1 or ksh[1] != 2 or vsh[1] != 2 or
            ksh[3] != 256 or vsh[3] != 256)
        {
            return error.Dspine2CacheShape;
        }
        if (ksh[2] != vsh[2] or @as(usize, @intCast(ksh[2])) != anchor_pos) return error.Dspine2CacheLenMismatch;
        const L: c_int = ksh[2];
        // [1,2,L,256] → reshape [2,L,256] → transpose(1,0,2) → [L,2,256]
        var sk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sk);
        try mlx.check(mlx.mlx_reshape(&sk, dv.k, &[_]c_int{ 2, L, 256 }, 3, s));
        var tk = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tk);
        try mlx.check(mlx.mlx_transpose_axes(&tk, sk, &[_]c_int{ 1, 0, 2 }, 3, s));
        qsa_k[l] = try self.track(allocator, tk);

        var sv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sv);
        try mlx.check(mlx.mlx_reshape(&sv, dv.v, &[_]c_int{ 2, L, 256 }, 3, s));
        var tv = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tv);
        try mlx.check(mlx.mlx_transpose_axes(&tv, sv, &[_]c_int{ 1, 0, 2 }, 3, s));
        qsa_v[l] = try self.track(allocator, tv);

        const sel_a = mlx.mlx_array_new_data(@ptrCast(&tap.sel[l]), &[_]c_int{ 1, @intCast(taps.MAX_SEL) }, 2, .int32);
        qsa_sel[l] = try self.track(allocator, sel_a);
        const cnt_a = mlx.mlx_array_new_data(&tap.cnt[l], &[_]c_int{1}, 1, .int32);
        qsa_cnt[l] = try self.track(allocator, cnt_a);
        if (dbg) log.info("[dspine2-group-dbg] qsa layer {d} done\n", .{l});
    }

    // GDN state tables (borrowed from the target's SSM entries) + boundary ring.
    const entries = gen.ctx.ssm_entries orelse return error.Dspine2NoSsm;
    var gdn_ssm: [2]A = undefined;
    var gdn_bnd_x: [2]A = undefined;
    for (0..2) |g| {
        const layer = model.gdn_layers[g];
        if (@as(usize, layer) >= entries.len) return error.Dspine2NoSsm;
        const e = &entries[layer];
        if (!e.initialized or e.ssm_state.ctx == null) return error.Dspine2NoSsm;
        gdn_ssm[g] = e.ssm_state;
        gdn_bnd_x[g] = tap.bnd_x[g];
    }
    const gdn_slot_v: i32 = 0;
    const gdn_slot = try self.track(allocator, i32Arr(&gdn_slot_v, &[_]c_int{1}));
    var bv: [3]bool = .{ false, false, false };
    {
        const nv: usize = @min(@as(usize, tap.bnd_valid[0]), 3);
        for (0..nv) |i| bv[3 - nv + i] = true;
    }
    const gdn_bnd_valid = try self.track(allocator, boolArr(&bv, &[_]c_int{ 1, 3 }));

    // The tap context keeps the rolling hidden as [1,1,H] (commit slices a
    // row of the [1,S,H] capture); the draft graph's `h_prev` is [c,H].
    var hp = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(hp);
    try mlx.check(mlx.mlx_reshape(&hp, tap.h_last, &[_]c_int{ 1, @intCast(model.cfg.hidden_size) }, 2, s));
    const h_prev = try self.track(allocator, hp);

    self.inp = .{
        .anc_tok = anc_tok,
        .anc_pos = anc_pos_a,
        .valid_prev = valid_prev,
        .h_prev = h_prev,
        .aux_prev = aux_prev,
        .qsa_k = qsa_k,
        .qsa_v = qsa_v,
        .qsa_sel = qsa_sel,
        .qsa_cnt = qsa_cnt,
        .gdn_ssm = gdn_ssm,
        .gdn_slot = gdn_slot,
        .gdn_bnd_x = gdn_bnd_x,
        .gdn_bnd_valid = gdn_bnd_valid,
        .emb = model.emb,
        .lm_head = model.lm_head,
        .c = 1,
    };
    return self;
}

/// Batched draft inputs for `c = taps_.len` slots of one model: per-slot tensors
/// are stacked along the batch axis and the graph runs its batched forms
/// (pre-gathered rank-4 `qsa_k/v`, pooled GDN states via `gdn_slot`, `[c]` token/pos).
pub fn buildInputsBatched(
    allocator: std.mem.Allocator,
    model: *const Dspine2Model,
    taps_: []const *const Dspine2TapCtx,
    gens: []const *const Generator,
    anchors: []const usize,
    s: S,
) !Built {
    const c: usize = taps_.len;
    if (c == 0 or c > 16 or gens.len != c or anchors.len != c) return error.Dspine2BatchSize;
    const c_i: c_int = @intCast(c);
    for (taps_, gens, anchors) |t, g, a| {
        if (t.h_last.ctx == null) return error.Dspine2TapShape;
        for (t.aux_last) |x| if (x.ctx == null) return error.Dspine2TapShape;
        for (t.bnd_x) |x| if (x.ctx == null) return error.Dspine2TapShape;
        if (t.committed_len != a) return error.Dspine2TapLag;
        if (g.ctx.ssm_entries == null) return error.Dspine2NoSsm;
    }

    var self = Built{ .inp = undefined, .owned = .empty };
    errdefer self.deinit(allocator);
    const dbg = std.c.getenv("DSPINE2_GROUP_DEBUG") != null;

    // ── host-side per-slot scalars ──
    var anc_tok_h: [16]i32 = undefined;
    var anc_pos_h: [16]i32 = undefined;
    var vp_h: [16]bool = undefined;
    var slot_h: [16]i32 = undefined;
    var bv_h: [16 * 3]bool = undefined;
    for (0..c) |k| {
        anc_tok_h[k] = @intCast(gens[k].next_token_id);
        const anc_pos_delta: i64 = if (gens[k].ctx.mrope_pos != null) gens[k].ctx.mrope_delta else 0;
        anc_pos_h[k] = @intCast(@as(i64, @intCast(anchors[k])) + anc_pos_delta);
        vp_h[k] = anchors[k] > 0;
        slot_h[k] = @intCast(k);
        var bv: [3]bool = .{ false, false, false };
        const nv: usize = @min(@as(usize, taps_[k].bnd_valid[0]), 3);
        for (0..nv) |i| bv[3 - nv + i] = true;
        @memcpy(bv_h[k * 3 .. k * 3 + 3], bv[0..3]);
    }
    const anc_tok = try self.track(allocator, i32Arr(&anc_tok_h, &[_]c_int{c_i}));
    const anc_pos_a = try self.track(allocator, i32Arr(&anc_pos_h, &[_]c_int{c_i}));
    const valid_prev = try self.track(allocator, boolArr(&vp_h, &[_]c_int{c_i}));
    const gdn_slot = try self.track(allocator, i32Arr(&slot_h, &[_]c_int{c_i}));
    const gdn_bnd_valid = try self.track(allocator, boolArr(&bv_h, &[_]c_int{ c_i, 3 }));

    // ── h_prev [c,H] and aux_prev [c,5,H] ──
    const h_prev: A = blk: {
        var rows: [16]A = undefined;
        var n_rows: usize = 0;
        defer {
            for (rows[0..n_rows]) |x| _ = mlx.mlx_array_free(x);
        }
        for (taps_[0..c], 0..) |t, k| {
            // `mlx_array` is a `{ctx}` handle: write into the row itself, not a
            // copy taken before reshape fills the pointer.
            rows[k] = mlx.mlx_array_new();
            n_rows = k + 1;
            try mlx.check(mlx.mlx_reshape(&rows[k], t.h_last, &[_]c_int{ 1, @intCast(model.cfg.hidden_size) }, 2, s));
        }
        break :blk try self.track(allocator, try concatAxis0(rows[0..c], s));
    };
    if (dbg) log.info("[dspine2-group-dbg] h_prev done\n", .{});
    const aux_prev: A = blk: {
        var rows: [16]A = undefined;
        var n_rows: usize = 0;
        defer {
            for (rows[0..n_rows]) |x| _ = mlx.mlx_array_free(x);
        }
        for (taps_[0..c], 0..) |t, k| {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (t.aux_last) |a| _ = mlx.mlx_vector_array_append_value(vec, a);
            rows[k] = mlx.mlx_array_new();
            n_rows = k + 1;
            try mlx.check(mlx.mlx_concatenate_axis(&rows[k], vec, 1, s));
        }
        break :blk try self.track(allocator, try concatAxis0(rows[0..c], s));
    };
    if (dbg) log.info("[dspine2-group-dbg] aux done\n", .{});

    // ── QSA: per-slot gather of the selected rows from that slot's dense view,
    // then stack to `[c,2048,2,256]` (the graph's batched rank-4 form). ──
    const sel_buf = try allocator.alloc(i32, c * taps.MAX_SEL);
    defer allocator.free(sel_buf);
    var qsa_k: [5]A = undefined;
    var qsa_v: [5]A = undefined;
    var qsa_sel: [5]A = undefined;
    var qsa_cnt: [5]A = undefined;
    for (0..5) |l| {
        const layer = model.qsa_layers[l];
        var gathered_k: [16]A = undefined;
        var gathered_v: [16]A = undefined;
        var n_g: usize = 0;
        // Free every temporary built for this layer, whichever path returns.
        defer {
            for (gathered_k[0..n_g]) |x| _ = mlx.mlx_array_free(x);
            for (gathered_v[0..n_g]) |x| _ = mlx.mlx_array_free(x);
        }
        var cnt_h: [16]i32 = undefined;
        for (taps_[0..c], 0..) |t, k| {
            var dv = try gens[k].ctx.cache.denseView(layer, s);
            defer dv.deinit();
            const ksh = mlx.getShape(dv.k);
            const vsh = mlx.getShape(dv.v);
            if (ksh.len != 4 or vsh.len != 4 or ksh[0] != 1 or vsh[0] != 1 or ksh[1] != 2 or vsh[1] != 2 or
                ksh[3] != 256 or vsh[3] != 256)
            {
                return error.Dspine2CacheShape;
            }
            if (ksh[2] != vsh[2] or @as(usize, @intCast(ksh[2])) != anchors[k]) return error.Dspine2CacheLenMismatch;
            const L: c_int = ksh[2];
            const sel_arr = mlx.mlx_array_new_data(@ptrCast(&t.sel[l]), &[_]c_int{@intCast(taps.MAX_SEL)}, 1, .int32);
            defer _ = mlx.mlx_array_free(sel_arr);
            // k: [1,2,L,256] → [2,L,256] → [L,2,256] → take(sel, axis 0) → [1,2048,2,256]
            var sk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sk);
            try mlx.check(mlx.mlx_reshape(&sk, dv.k, &[_]c_int{ 2, L, 256 }, 3, s));
            var tk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tk);
            try mlx.check(mlx.mlx_transpose_axes(&tk, sk, &[_]c_int{ 1, 0, 2 }, 3, s));
            gathered_k[k] = try gatherSel(tk, sel_arr, s);

            var sv = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sv);
            try mlx.check(mlx.mlx_reshape(&sv, dv.v, &[_]c_int{ 2, L, 256 }, 3, s));
            var tv = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tv);
            try mlx.check(mlx.mlx_transpose_axes(&tv, sv, &[_]c_int{ 1, 0, 2 }, 3, s));
            gathered_v[k] = try gatherSel(tv, sel_arr, s);
            n_g = k + 1;

            @memcpy(sel_buf[k * taps.MAX_SEL .. (k + 1) * taps.MAX_SEL], t.sel[l][0..]);
            cnt_h[k] = t.cnt[l];
        }
        qsa_k[l] = try self.track(allocator, try concatAxis0(gathered_k[0..c], s));
        qsa_v[l] = try self.track(allocator, try concatAxis0(gathered_v[0..c], s));
        const sel_a = mlx.mlx_array_new_data(@ptrCast(sel_buf.ptr), &[_]c_int{ c_i, @intCast(taps.MAX_SEL) }, 2, .int32);
        qsa_sel[l] = try self.track(allocator, sel_a);
        const cnt_a = mlx.mlx_array_new_data(&cnt_h, &[_]c_int{c_i}, 1, .int32);
        qsa_cnt[l] = try self.track(allocator, cnt_a);
        if (dbg) log.info("[dspine2-group-dbg] qsa layer {d} done\n", .{l});
    }

    // ── GDN: pooled states (one row per slot) + boundary ring ──
    var gdn_ssm: [2]A = undefined;
    var gdn_bnd_x: [2]A = undefined;
    for (0..2) |g| {
        const layer = model.gdn_layers[g];
        var pool: [16]A = undefined;
        var bnd: [16]A = undefined;
        for (taps_[0..c], 0..) |t, k| {
            const entries = gens[k].ctx.ssm_entries orelse return error.Dspine2NoSsm;
            if (@as(usize, layer) >= entries.len) return error.Dspine2NoSsm;
            const e = &entries[layer];
            if (!e.initialized or e.ssm_state.ctx == null) return error.Dspine2NoSsm;
            const esh = mlx.getShape(e.ssm_state);
            if (esh.len < 3) return error.Dspine2NoSsm;
            pool[k] = e.ssm_state;
            bnd[k] = t.bnd_x[g];
        }
        gdn_ssm[g] = try self.track(allocator, try concatAxis0(pool[0..c], s));
        gdn_bnd_x[g] = try self.track(allocator, try concatAxis0(bnd[0..c], s));
        if (dbg) log.info("[dspine2-group-dbg] gdn layer {d} done\n", .{g});
    }

    self.inp = .{
        .anc_tok = anc_tok,
        .anc_pos = anc_pos_a,
        .valid_prev = valid_prev,
        .h_prev = h_prev,
        .aux_prev = aux_prev,
        .qsa_k = qsa_k,
        .qsa_v = qsa_v,
        .qsa_sel = qsa_sel,
        .qsa_cnt = qsa_cnt,
        .gdn_ssm = gdn_ssm,
        .gdn_slot = gdn_slot,
        .gdn_bnd_x = gdn_bnd_x,
        .gdn_bnd_valid = gdn_bnd_valid,
        .emb = model.emb,
        .lm_head = model.lm_head,
        .c = c_i,
    };
    return self;
}

/// Gather the `MAX_SEL` selected rows of a per-slot QSA table `[L,2,256]` with
/// `sel` `[2048]` i32 → owned `[1,2048,2,256]` (the graph's rank-4 per-slot form).
fn gatherSel(table: A, sel: A, s: S) !A {
    var g = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_take_axis(&g, table, sel, 0, s));
    var g4 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(g4);
    try mlx.check(mlx.mlx_reshape(&g4, g, &[_]c_int{ 1, @intCast(taps.MAX_SEL), 2, 256 }, 4, s));
    _ = mlx.mlx_array_free(g);
    return g4;
}

fn concatAxis0(parts: []const A, s: S) !A {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (parts) |x| _ = mlx.mlx_vector_array_append_value(vec, x);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    return out;
}
