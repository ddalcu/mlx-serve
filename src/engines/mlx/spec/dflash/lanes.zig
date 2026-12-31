//! One DFlash assistant forward and one proposal head over 2..MAX_LANES requests, each lane on its own context.

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const ops = @import("../../../../mlx/ops.zig");
const dflash = @import("dflash.zig");
const Transformer = @import("../../transformer.zig").Transformer;

const Array = mlx.mlx_array;
const Graph = ops.Graph;

pub const MAX_LANES: usize = 4;

pub const Lane = struct {
    ctx: *dflash.DflashCtx,
    anchor_id: u32,
    temperature: f32,
    rand: std.Random,
};

pub const Draft = struct {
    ids: []u32,
    path: ?dflash.SelectedPath = null,

    pub fn deinit(self: *Draft, allocator: std.mem.Allocator) void {
        allocator.free(self.ids);
        if (self.path) |*p| p.deinit(allocator);
    }
};

pub const LaneError = error{ DflashLanesUnsupported, DflashLaneCount, DflashLaneWidth, DflashLaneContext };

pub fn supported(model: *const dflash.DflashModel) bool {
    return model.lilicorr == null and model.markov == null and !model.config.anchor_row_drafts;
}

fn slides(cfg: *const dflash.DflashConfig) bool {
    return std.mem.indexOfScalar(dflash.LayerType, cfg.layer_types, .sliding_attention) != null;
}

fn checkWidth(cfg: *const dflash.DflashConfig, block_rows: u32, drafts: u32) LaneError!void {
    if (drafts == 0 or drafts >= block_rows or block_rows > cfg.block_size) return error.DflashLaneWidth;
    if (block_rows > cfg.sliding_window and slides(cfg)) return error.DflashLaneWidth;
}

fn checkDistinct(ctxs: []const *dflash.DflashCtx) LaneError!void {
    for (ctxs, 0..) |c, i| {
        if (std.mem.indexOfScalar(*dflash.DflashCtx, ctxs[0..i], c) != null) return error.DflashLaneContext;
    }
}

fn contextsOf(lanes: []const Lane, buf: *[MAX_LANES]*dflash.DflashCtx) LaneError![]const *dflash.DflashCtx {
    if (lanes.len < 2 or lanes.len > MAX_LANES) return error.DflashLaneCount;
    for (lanes, buf[0..lanes.len]) |lane, *c| {
        if (lane.ctx.absLen() == lane.ctx.base_pos) return error.DflashLaneContext;
        c.* = lane.ctx;
    }
    const ctxs = buf[0..lanes.len];
    try checkDistinct(ctxs);
    return ctxs;
}

const Marks = struct {
    ctxs: []const *dflash.DflashCtx,
    steps: [MAX_LANES]usize = undefined,

    fn take(ctxs: []const *dflash.DflashCtx) Marks {
        var m = Marks{ .ctxs = ctxs };
        for (ctxs, m.steps[0..ctxs.len]) |c, *step| step.* = c.cache.step;
        return m;
    }

    fn rewind(m: *const Marks, s: mlx.mlx_stream) !void {
        var first: ?anyerror = null;
        for (m.ctxs, m.steps[0..m.ctxs.len]) |c, step| c.cache.truncate(step, s) catch |e| {
            if (first == null) first = e;
        };
        if (first) |e| return e;
    }
};

const Conv = struct { hidden: Array, finish: Array };

fn convolve(g: *Graph, x: Array, kernels: Array, base: Array, group_size: u32) !Array {
    var c = g.scope();
    defer c.deinit();
    var outs: [MAX_LANES]Array = undefined;
    const n: usize = @intCast(ops.shape(x)[0]);
    for (outs[0..n], 0..) |*o, i| {
        const row: c_int = @intCast(i);
        o.* = try c.adopt(try dflash.groupedDynConv(try c.sliceAxis(x, 0, row, row + 1), try c.sliceAxis(kernels, 0, row, row + 1), base, group_size, c.s));
    }
    return g.keep(try c.concat(outs[0..n], 0));
}

fn convBase(g: *Graph, conv: *const dflash.DynConv, half: c_int) !Array {
    const ready = if (half == 0) conv.base0 else conv.base1;
    if (ready.ctx != null) return ready;
    return g.adopt(try dflash.baseKernelHalf(conv.base_kernel, half, g.s));
}

fn convPrepare(g: *Graph, conv: *const dflash.DynConv, normed: Array, cfg: *const dflash.DflashConfig) !Conv {
    const sh = ops.shape(normed);
    const taps: c_int = @intCast(cfg.conv_kernel_size);
    const groups = @divExact(sh[2], @as(c_int, @intCast(cfg.conv_group_size)));
    const flat = try g.adopt(try conv.kernel_projection.apply(normed, g.s));
    const both = try g.reshape(flat, &.{ sh[0], sh[1], 2, taps, groups });
    var halves: [2]Array = undefined;
    for (&halves, 0..) |*h, i| {
        const lo: c_int = @intCast(i);
        h.* = try g.reshape(try g.sliceAxis(both, 2, lo, lo + 1), &.{ sh[0], sh[1], taps, groups });
    }
    return .{ .hidden = try convolve(g, normed, halves[0], try convBase(g, conv, 0), cfg.conv_group_size), .finish = halves[1] };
}

const Positions = struct {
    offsets: Array,
    skips: [MAX_LANES]usize,
    masks: [MAX_LANES]?Array,
};

fn positions(g: *Graph, cfg: *const dflash.DflashConfig, marks: *const Marks, block_rows: u32) !Positions {
    const n = marks.ctxs.len;
    var offsets: [MAX_LANES]i32 = undefined;
    var p = Positions{ .offsets = undefined, .skips = @splat(0), .masks = @splat(null) };
    for (marks.ctxs, 0..) |ctx, i| {
        const anchor_pos = ctx.absLen();
        const len = marks.steps[i];
        offsets[i] = @intCast(anchor_pos);
        if (!slides(cfg)) continue;
        p.skips[i] = @min(len, (anchor_pos -| (cfg.sliding_window - 1)) -| ctx.base_pos);
        const mask = try dflash.buildBlockMask(.sliding_attention, ctx.base_pos + p.skips[i], len - p.skips[i], anchor_pos, block_rows, cfg.sliding_window, cfg.is_causal, g.s);
        if (mask) |m| p.masks[i] = try g.adopt(m);
    }
    p.offsets = try g.fromSlice(i32, offsets[0..n], &.{@intCast(n)});
    return p;
}

fn attention(g: *Graph, model: *const dflash.DflashModel, li: usize, x: Array, ctxs: []const *dflash.DflashCtx, pos: *const Positions) !Array {
    const cfg = &model.config;
    const lw = &model.layers[li];
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const sliding = lw.layer_type == .sliding_attention;

    var raw: [3]Array = undefined;
    if (lw.qkv) |*joined| {
        const all = try g.adopt(try joined.apply(x, g.s));
        var lo: c_int = 0;
        for (&raw, [_]c_int{ heads * hd, kv_heads * hd, kv_heads * hd }) |*r, width| {
            r.* = try g.sliceAxis(all, 2, lo, lo + width);
            lo += width;
        }
    } else for (&raw, [_]*const dflash.DflashLinear{ &lw.q, &lw.k, &lw.v }) |*r, lin| {
        r.* = try g.adopt(try lin.apply(x, g.s));
    }

    const sh = ops.shape(x);
    var split: [3]Array = undefined;
    for (&split, raw, [_]c_int{ heads, kv_heads, kv_heads }, [_]?Array{ lw.q_norm, lw.k_norm, null }) |*out, r, h, norm| {
        var t = try g.reshape(r, &.{ sh[0], sh[1], h, hd });
        if (norm) |w| t = try g.rmsNorm(t, w, cfg.rms_norm_eps);
        t = try g.transpose(t, &.{ 0, 2, 1, 3 });
        if (norm != null and !lw.no_rope)
            t = try g.call(mlx.mlx_fast_rope_dynamic, .{ t, hd, cfg.rope_traditional, mlx.mlx_optional_float.some(cfg.rope_theta), 1.0, pos.offsets, Array{} });
        out.* = t;
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const open: [*:0]const u8 = if (cfg.is_causal) "causal" else "";
    var outs: [MAX_LANES]Array = undefined;
    for (ctxs, 0..) |ctx, i| {
        const row: c_int = @intCast(i);
        const q = try g.sliceAxis(split[0], 0, row, row + 1);
        const k = try g.sliceAxis(split[1], 0, row, row + 1);
        const v = try g.sliceAxis(split[2], 0, row, row + 1);
        const view = try ctx.cache.update(@intCast(li), k, v, g.s, 0);
        var keys = view.k;
        var values = view.v;
        if (sliding and pos.skips[i] > 0) {
            const lo: c_int = @intCast(pos.skips[i]);
            const hi = ops.shape(view.k)[2];
            keys = try g.sliceAxis(view.k, 2, lo, hi);
            values = try g.sliceAxis(view.v, 2, lo, hi);
        }
        const mask = if (sliding) pos.masks[i] else null;
        outs[i] = try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, keys, values, scale, if (mask == null) open else "array", mask orelse Array{}, lw.attn_sink, false });
    }
    return g.adopt(try lw.o.apply(try g.mergeHeads(try g.concat(outs[0..ctxs.len], 0)), g.s));
}

fn mlp(g: *Graph, model: *const dflash.DflashModel, lw: *const dflash.DflashLayer, x: Array) !Array {
    var gate: Array = undefined;
    var up: Array = undefined;
    if (lw.gate_up) |*joined| {
        const inter: c_int = @intCast(model.config.intermediate_size);
        const all = try g.adopt(try joined.apply(x, g.s));
        gate = try g.sliceAxis(all, 2, 0, inter);
        up = try g.sliceAxis(all, 2, inter, 2 * inter);
    } else {
        gate = try g.adopt(try lw.gate.apply(x, g.s));
        up = try g.adopt(try lw.up.apply(x, g.s));
    }
    return g.adopt(try lw.down.apply(try g.adopt(try dflash.swiglu(gate, up, g.s)), g.s));
}

pub fn forwardBlockLanes(
    allocator: std.mem.Allocator,
    model: *const dflash.DflashModel,
    lanes: []const Lane,
    noise_embeds: Array,
) !Array {
    if (!supported(model)) return error.DflashLanesUnsupported;
    var buf: [MAX_LANES]*dflash.DflashCtx = undefined;
    const ctxs = try contextsOf(lanes, &buf);
    const nsh = ops.shape(noise_embeds);
    if (nsh.len != 3 or nsh[0] != @as(c_int, @intCast(lanes.len))) return error.DflashLaneCount;
    const block_rows: u32 = @intCast(nsh[1]);
    const cfg = &model.config;
    try checkWidth(cfg, block_rows, 1);

    var g = Graph.init(allocator, model.s);
    defer g.deinit();
    const marks = Marks.take(ctxs);
    errdefer marks.rewind(model.s) catch {};
    const pos = try positions(&g, cfg, &marks, block_rows);

    var x = try g.adopt(try dflash.toDrafterDtype(noise_embeds, model.enc_norm, g.s));
    for (model.layers, 0..) |*lw, li| {
        inline for (.{ .{ lw.input_norm, &lw.attention_conv }, .{ lw.post_attn_norm, &lw.mlp_conv } }, 0..) |sub, half| {
            var layer = g.scope();
            defer layer.deinit();
            const normed = try layer.rmsNorm(x, sub[0], cfg.rms_norm_eps);
            const prep: ?Conv = if (sub[1].*) |*conv| try convPrepare(&layer, conv, normed, cfg) else null;
            const in = if (prep) |p| p.hidden else normed;
            var y = if (half == 0) try attention(&layer, model, li, in, ctxs, &pos) else try mlp(&layer, model, lw, in);
            if (sub[1].*) |*conv| y = try convolve(&layer, y, prep.?.finish, try convBase(&layer, conv, 1), cfg.conv_group_size);
            const next = try g.keep(try layer.add(x, y));
            g.drop(x);
            x = next;
        }
    }
    try marks.rewind(model.s);
    return g.escape(try g.rmsNorm(x, model.final_norm, cfg.rms_norm_eps));
}

pub fn draft(
    allocator: std.mem.Allocator,
    model: *const dflash.DflashModel,
    target: *const Transformer,
    lanes: []const Lane,
    block_rows: u32,
    drafts: u32,
    out: []Draft,
) !void {
    if (!supported(model)) return error.DflashLanesUnsupported;
    var buf: [MAX_LANES]*dflash.DflashCtx = undefined;
    _ = try contextsOf(lanes, &buf);
    if (out.len != lanes.len) return error.DflashLaneCount;
    try checkWidth(&model.config, block_rows, drafts);

    var g = Graph.init(allocator, model.s);
    defer g.deinit();
    const n: c_int = @intCast(lanes.len);
    const ids = try allocator.alloc(i32, lanes.len * block_rows);
    defer allocator.free(ids);
    @memset(ids, @intCast(model.config.mask_token_id));
    for (lanes, 0..) |lane, i| ids[i * block_rows] = @intCast(lane.anchor_id);
    const noise = try g.adopt(try target.rawEmbedding(try g.fromSlice(i32, ids, &.{ n, @intCast(block_rows) })));
    const hidden = try g.adopt(try forwardBlockLanes(allocator, model, lanes, noise));
    const width = ops.shape(hidden)[2];
    const m: c_int = @intCast(drafts);
    const rows = try g.reshape(try g.sliceAxis(hidden, 1, 1, 1 + m), &.{ 1, n * m, width });
    const logits = try g.adopt(try model.draftLogits(target, rows));

    var made: [MAX_LANES]Draft = undefined;
    var count: usize = 0;
    errdefer for (made[0..count]) |*d| d.deinit(allocator);
    if (model.selector) |*sel| {
        const lat = try latticeLanes(&g, sel, model.config.selector_top_k, rows, logits, lanes, drafts);
        for (lanes, 0..) |lane, i| {
            var path = try dflash.tracePath(allocator, lat.lane(i), lane.temperature, lane.rand);
            errdefer path.deinit(allocator);
            made[i] = .{ .ids = try allocator.dupe(u32, path.ids), .path = path };
            count += 1;
        }
    } else {
        const best = try g.astype(try g.argmax(logits, 2, false), .int32);
        try ops.eval(best);
        const data = mlx.mlx_array_data_int32(best) orelse return error.MlxArrayDataNull;
        for (0..lanes.len) |i| {
            const picked = try allocator.alloc(u32, drafts);
            for (picked, data[i * drafts ..][0..drafts]) |*p, id| p.* = @intCast(id);
            made[i] = .{ .ids = picked };
            count += 1;
        }
    }
    @memcpy(out, made[0..count]);
}

const Lattices = struct {
    m: usize,
    k: usize,
    cands: [*]const i32,
    unary: [*]const f32,
    e0: [*]const f32,
    e: ?[*]const f32,

    fn lane(self: *const Lattices, i: usize) dflash.LatticeView {
        const row = self.m * self.k;
        const pairs = (self.m - 1) * self.k * self.k;
        return .{
            .m = self.m,
            .k = self.k,
            .cands = self.cands[i * row ..][0..row],
            .unary = self.unary[i * row ..][0..row],
            .e0 = self.e0[i * self.k ..][0..self.k],
            .e = if (self.e) |e| e[i * pairs ..][0..pairs] else &.{},
        };
    }
};

fn latticeLanes(g: *Graph, sel: *const dflash.Selector, top_k: u32, rows: Array, logits: Array, lanes: []const Lane, drafts: u32) !Lattices {
    const n: c_int = @intCast(lanes.len);
    const m: c_int = @intCast(drafts);
    const vocab = ops.shape(logits)[2];
    const k: c_int = @min(@as(c_int, @intCast(top_k)), vocab);

    var cands: Array = undefined;
    var unary: Array = undefined;
    if (try dflash.topKRows(logits, @intCast(k), g.s)) |top| {
        cands = g.adopt(top[0]) catch |err| {
            _ = mlx.mlx_array_free(top[1]);
            return err;
        };
        unary = try g.adopt(top[1]);
    } else {
        cands = try g.astype(try g.sliceAxis(try g.argpartition(logits, vocab - k, 2), 2, vocab - k, vocab), .int32);
        unary = try g.astype(try g.takeAlong(logits, cands, 2), .float32);
    }

    const hp = try g.adopt(try sel.hidden_projection.apply(rows, g.s));
    const rank = ops.shape(hp)[2];
    const h = try g.reshape(hp, &.{ n, m, 1, rank });
    const flat = try g.reshape(cands, &.{n * m * k});
    const succ = try g.reshape(try g.take(sel.succ_codebook, flat, 0), &.{ n, m, k, rank });
    const pred = try g.reshape(try g.take(sel.pred_codebook, flat, 0), &.{ n, m, k, rank });

    var anchor_ids: [MAX_LANES]i32 = undefined;
    for (lanes, anchor_ids[0..lanes.len]) |lane, *id| id.* = @intCast(lane.anchor_id);
    const anchors = try g.take(sel.pred_codebook, try g.fromSlice(i32, anchor_ids[0..lanes.len], &.{n}), 0);
    const from_anchor = try g.mul(try g.reshape(anchors, &.{ n, 1, rank }), try g.reshape(try g.sliceAxis(h, 1, 0, 1), &.{ n, 1, rank }));
    const first = try g.transpose(try g.reshape(try g.sliceAxis(succ, 1, 0, 1), &.{ n, k, rank }), &.{ 0, 2, 1 });
    const e0 = try g.astype(try g.matmul(from_anchor, first), .float32);

    var e: ?Array = null;
    if (m > 1) {
        const from = try g.mul(try g.sliceAxis(pred, 1, 0, m - 1), try g.sliceAxis(h, 1, 1, m));
        const to = try g.transpose(try g.sliceAxis(succ, 1, 1, m), &.{ 0, 1, 3, 2 });
        e = try g.astype(try g.matmul(from, to), .float32);
    }

    try ops.evalMany(&.{ cands, unary, e0, e orelse e0 });
    return .{
        .m = drafts,
        .k = @intCast(k),
        .cands = mlx.mlx_array_data_int32(cands) orelse return error.MlxArrayDataNull,
        .unary = mlx.mlx_array_data_float32(unary) orelse return error.MlxArrayDataNull,
        .e0 = mlx.mlx_array_data_float32(e0) orelse return error.MlxArrayDataNull,
        .e = if (e) |pairs| mlx.mlx_array_data_float32(pairs) orelse return error.MlxArrayDataNull else null,
    };
}

pub fn appendContext(
    allocator: std.mem.Allocator,
    model: *const dflash.DflashModel,
    ctxs: []const *dflash.DflashCtx,
    captures: []const Array,
    commits: []const u32,
) !void {
    if (!supported(model)) return error.DflashLanesUnsupported;
    if (ctxs.len == 0 or ctxs.len > MAX_LANES or commits.len != ctxs.len) return error.DflashLaneCount;
    try checkDistinct(ctxs);
    if (captures.len != model.config.target_layer_ids.len) return error.DflashCaptureMissing;
    for (captures) |c| if (c.ctx == null) return error.DflashCaptureMissing;
    const csh = ops.shape(captures[0]);
    if (csh.len != 3) return error.DflashCaptureMissing;
    if (csh[0] != @as(c_int, @intCast(ctxs.len))) return error.DflashLaneCount;
    const rows: u32 = @intCast(csh[1]);
    var total: usize = 0;
    for (commits) |c| {
        if (c > rows) return error.DflashLaneWidth;
        total += c;
    }
    if (total == 0) return;

    var g = Graph.init(allocator, model.s);
    defer g.deinit();
    const kept = try allocator.alloc(i32, total);
    defer allocator.free(kept);
    var at: usize = 0;
    for (commits, 0..) |c, i| for (0..c) |r| {
        kept[at] = @intCast(i * rows + r);
        at += 1;
    };
    const enc = try g.adopt(try dflash.encodeContext(model, captures));
    const joined = try g.reshape(enc, &.{ 1, csh[0] * csh[1], ops.shape(enc)[2] });
    const x = try g.take(joined, try g.fromSlice(i32, kept, &.{@intCast(total)}), 1);

    const cfg = &model.config;
    const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
    const marks = Marks.take(ctxs);
    errdefer marks.rewind(model.s) catch {};
    for (model.layers, 0..) |*lw, li| {
        var layer = g.scope();
        defer layer.deinit();
        var k_all: Array = undefined;
        var v_all: Array = undefined;
        if (lw.kv) |*kv| {
            const both = try layer.adopt(try kv.apply(x, g.s));
            k_all = try layer.sliceAxis(both, 2, 0, kv_dim);
            v_all = try layer.sliceAxis(both, 2, kv_dim, 2 * kv_dim);
        } else {
            k_all = try layer.adopt(try lw.k.apply(x, g.s));
            v_all = try layer.adopt(try lw.v.apply(x, g.s));
        }
        var lo: c_int = 0;
        for (ctxs, commits, 0..) |ctx, c, i| {
            if (c == 0) continue;
            const hi = lo + @as(c_int, @intCast(c));
            const first_pos = ctx.base_pos + marks.steps[i];
            const k = try layer.adopt(try dflash.finishHeads(try layer.sliceAxis(k_all, 1, lo, hi), lw.k_norm, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, first_pos, !lw.no_rope, cfg.rope_traditional, g.s));
            const v = try layer.adopt(try dflash.finishHeadsNoNorm(try layer.sliceAxis(v_all, 1, lo, hi), cfg.num_key_value_heads, cfg.head_dim, g.s));
            _ = try ctx.cache.update(@intCast(li), k, v, g.s, 0);
            lo = hi;
        }
    }
}

// ── Tests ──

const testing = std.testing;
const env = @import("../../../../env.zig");
const model_mod = @import("../../../../sdk/config/model.zig");
const plugin_driver = @import("../../plugin/driver.zig");
const dflash_group_plan = @import("../dflash_group_plan.zig");
const TinyFix = dflash.TinyFix;

fn needsGpu() !void {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
}

fn randomF32(g: *Graph, sh: []const c_int, seed: u64) !Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    return g.call(mlx.mlx_random_normal, .{ sh.ptr, sh.len, mlx.mlx_dtype.float32, @as(f32, 0), @as(f32, 1), key });
}

fn randomBf16(g: *Graph, sh: []const c_int, seed: u64) !Array {
    const x = try g.astype(try randomF32(g, sh, seed), .bfloat16);
    try ops.eval(x);
    return x;
}

fn denseLinear(g: *Graph, in: c_int, out: c_int, seed: u64) !dflash.DflashLinear {
    return .{ .w = g.escape(try randomBf16(g, &.{ in, out }, seed)), .scales = mlx.mlx_array_new(), .biases = mlx.mlx_array_new() };
}

fn relErr(got: Array, want: Array, s: mlx.mlx_stream) !f64 {
    try testing.expectEqualSlices(c_int, ops.shape(want), ops.shape(got));
    const a = try TinyFix.readF32(got, testing.allocator, s);
    defer testing.allocator.free(a);
    const b = try TinyFix.readF32(want, testing.allocator, s);
    defer testing.allocator.free(b);
    var diff: f64 = 0;
    var ref: f64 = 0;
    for (a, b) |x, y| {
        try testing.expect(std.math.isFinite(x) and std.math.isFinite(y));
        diff += (@as(f64, x) - y) * (@as(f64, x) - y);
        ref += @as(f64, y) * y;
    }
    try testing.expect(ref > 0);
    return @sqrt(diff / ref);
}

const Arm = struct { selector: bool = true, causal: bool = false, bits: u32 = 0 };

const ARMS = [_]Arm{ .{}, .{ .causal = true }, .{ .bits = 4 }, .{ .selector = false } };

const Rig = struct {
    trunk_dir: std.testing.TmpDir,
    drafter_dir: std.testing.TmpDir,
    config: model_mod.ModelConfig,
    xfm: Transformer,
    model: dflash.DflashModel,

    const BLOCK = 8;

    fn init(self: *Rig, arm: Arm) !void {
        const a = testing.allocator;
        const s = mlx.gpuStream();
        const io = std.Io.Threaded.global_single_threaded.io();
        self.trunk_dir = testing.tmpDir(.{});
        errdefer self.trunk_dir.cleanup();
        var trunk_buf: [512]u8 = undefined;
        const trunk = trunk_buf[0..try self.trunk_dir.dir.realPath(io, &trunk_buf)];
        try TinyFix.writeTrunk(io, self.trunk_dir.dir, trunk, s);
        self.drafter_dir = testing.tmpDir(.{});
        errdefer self.drafter_dir.cleanup();
        var drafter_buf: [512]u8 = undefined;
        const drafter = drafter_buf[0..try self.drafter_dir.dir.realPath(io, &drafter_buf)];
        if (arm.selector)
            try TinyFix.writeAssistant2(io, self.drafter_dir.dir, drafter, s, false)
        else
            try TinyFix.writeAssistant(io, self.drafter_dir.dir, drafter, s);
        const wide = try std.mem.replaceOwned(u8, a, if (arm.selector) TinyFix.ASSISTANT2_CONFIG else TinyFix.ASSISTANT_CONFIG, "\"block_size\": 4", "\"block_size\": 8");
        defer a.free(wide);
        const slid = try std.mem.replaceOwned(u8, a, wide, "\"sliding_window\": 8", "\"sliding_window\": 12");
        defer a.free(slid);
        const json = try std.mem.replaceOwned(u8, a, slid, "\"is_causal\": false", if (arm.causal) "\"is_causal\": true" else "\"is_causal\": false");
        defer a.free(json);
        try self.drafter_dir.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });

        self.config = try model_mod.parseConfig(io, a, trunk);
        errdefer self.config.deinit(a);
        self.xfm = try plugin_driver.load(io, a, &self.config, trunk, s);
        errdefer self.xfm.deinit();
        self.model = try dflash.loadDflashQuant(io, a, s, drafter, arm.bits);
        errdefer self.model.deinit();
        try testing.expectEqual(@as(u32, BLOCK), self.model.config.block_size);
        try testing.expectEqual(arm.causal, self.model.config.is_causal);

        var g = Graph.init(a, s);
        defer g.deinit();
        self.model.own_lm_head = try denseLinear(&g, TinyFix.HIDDEN, TinyFix.VOCAB, 900);
        self.model.config.draft_vocab_size = TinyFix.VOCAB;
        if (self.model.selector) |*sel| for ([_]*Array{ &sel.pred_codebook, &sel.succ_codebook }, 901..) |book, seed| {
            _ = mlx.mlx_array_free(book.*);
            book.* = g.escape(try randomBf16(&g, &.{ TinyFix.VOCAB, TinyFix.SEL_RANK }, seed));
        };
        try self.model.bind(&self.xfm);
        if (arm.bits == 4) _ = try self.model.tileLaneWeights(.bfloat16, s);
    }

    fn deinit(self: *Rig) void {
        self.model.deinit();
        self.xfm.deinit();
        self.config.deinit(testing.allocator);
        self.drafter_dir.cleanup();
        self.trunk_dir.cleanup();
    }
};

const Seat = struct { len: u32, base: usize = 0, anchor: u32, seed: u64, temperature: f32 = 0 };

const Table = struct {
    ctxs: [MAX_LANES]dflash.DflashCtx = undefined,
    prngs: [MAX_LANES]std.Random.DefaultPrng = undefined,
    lanes: [MAX_LANES]Lane = undefined,
    n: usize = 0,

    fn seat(self: *Table, model: *const dflash.DflashModel, seats: []const Seat) !void {
        const s = model.s;
        for (seats) |st| {
            const i = self.n;
            self.ctxs[i] = try .init(testing.allocator, model, st.base);
            self.n += 1;
            var g = Graph.init(testing.allocator, s);
            defer g.deinit();
            const caps = try testCaptures(&g, model, 1, st.len, st.seed);
            try dflash.appendContext(model, &self.ctxs[i], caps[0..model.config.target_layer_ids.len], st.base);
            self.prngs[i] = .init(st.seed);
            self.lanes[i] = .{ .ctx = &self.ctxs[i], .anchor_id = st.anchor, .temperature = st.temperature, .rand = self.prngs[i].random() };
        }
    }

    fn deinit(self: *Table) void {
        for (self.ctxs[0..self.n]) |*c| c.deinit();
    }
};

fn testCaptures(g: *Graph, model: *const dflash.DflashModel, n: c_int, rows: u32, seed: u64) ![16]Array {
    var out: [16]Array = undefined;
    for (out[0..model.config.target_layer_ids.len], 0..) |*c, i|
        c.* = try randomBf16(g, &.{ n, @intCast(rows), @intCast(model.config.hidden_size) }, seed * 100 + i);
    return out;
}

fn soloHidden(g: *Graph, rig: *const Rig, lane: Lane, block_rows: u32) !Array {
    var ids: [Rig.BLOCK]i32 = @splat(@intCast(rig.model.config.mask_token_id));
    ids[0] = @intCast(lane.anchor_id);
    const noise = try g.adopt(try rig.xfm.rawEmbedding(try g.fromSlice(i32, ids[0..block_rows], &.{ 1, @intCast(block_rows) })));
    return g.adopt(try dflash.forwardBlock(&rig.model, lane.ctx, noise, lane.ctx.absLen()));
}

const EVEN = [_]Seat{
    .{ .len = 20, .anchor = 3, .seed = 11 },
    .{ .len = 20, .anchor = 17, .seed = 12 },
    .{ .len = 20, .anchor = 40, .seed = 13, .temperature = 0.8 },
    .{ .len = 20, .anchor = 99, .seed = 14, .temperature = 1.3 },
};
const UNEVEN = [_]Seat{
    .{ .len = 3, .anchor = 3, .seed = 21 },
    .{ .len = 41, .anchor = 17, .seed = 22, .temperature = 0.8 },
    .{ .len = 9, .base = 30, .anchor = 40, .seed = 23 },
    .{ .len = 14, .anchor = 99, .seed = 24, .temperature = 1.3 },
};
const Shape = struct { n: usize, block_rows: u32 };
const SHAPES = [_]Shape{ .{ .n = 2, .block_rows = 8 }, .{ .n = 3, .block_rows = 5 }, .{ .n = 4, .block_rows = 4 }, .{ .n = 4, .block_rows = 8 } };

test "dflash lanes: each lane's block forward is its solo forward, contexts equal or not, and leaves no trace" {
    try needsGpu();
    const s = mlx.gpuStream();
    for (ARMS) |arm| {
        var rig: Rig = undefined;
        try rig.init(arm);
        defer rig.deinit();
        for ([_][]const Seat{ &EVEN, &UNEVEN }) |seats| for (SHAPES) |shape| {
            var table: Table = .{};
            defer table.deinit();
            try table.seat(&rig.model, seats[0..shape.n]);
            const lanes = table.lanes[0..shape.n];
            var g = Graph.init(testing.allocator, s);
            defer g.deinit();
            var want: [MAX_LANES]Array = undefined;
            var noise: [MAX_LANES]Array = undefined;
            var keys: [MAX_LANES]Array = undefined;
            for (lanes, 0..) |lane, i| {
                want[i] = try soloHidden(&g, &rig, lane, shape.block_rows);
                keys[i] = try g.keep(lane.ctx.cache.entries[0].key_view);
                var ids: [Rig.BLOCK]i32 = @splat(@intCast(rig.model.config.mask_token_id));
                ids[0] = @intCast(lane.anchor_id);
                noise[i] = try g.adopt(try rig.xfm.rawEmbedding(try g.fromSlice(i32, ids[0..shape.block_rows], &.{ 1, @intCast(shape.block_rows) })));
            }
            const got = try g.adopt(try forwardBlockLanes(testing.allocator, &rig.model, lanes, try g.concat(noise[0..shape.n], 0)));
            for (lanes, 0..) |lane, i| {
                const row: c_int = @intCast(i);
                try testing.expect(try relErr(try g.sliceAxis(got, 0, row, row + 1), want[i], s) < 0.02);
                try testing.expectEqual(@as(usize, seats[i].len), lane.ctx.cache.step);
                try ops.expectBitEqual(lane.ctx.cache.entries[0].key_view, keys[i]);
            }
        };
    }
}

test "dflash lanes: a lane's draft keeps every bit when its neighbours change" {
    try needsGpu();
    const others = [_]Seat{
        .{ .len = 33, .anchor = 64, .seed = 31, .temperature = 0.5 },
        .{ .len = 6, .base = 9, .anchor = 5, .seed = 32 },
        .{ .len = 27, .anchor = 120, .seed = 33, .temperature = 2.0 },
    };
    for (ARMS) |arm| {
        var rig: Rig = undefined;
        try rig.init(arm);
        defer rig.deinit();
        for ([_]f32{ 0, 0.9 }) |temperature| for (SHAPES) |shape| {
            var first: ?Draft = null;
            defer if (first) |*d| d.deinit(testing.allocator);
            for ([_][]const Seat{ UNEVEN[1..], &others }) |company| {
                var seats: [MAX_LANES]Seat = undefined;
                seats[0] = .{ .len = 25, .anchor = 7, .seed = 30, .temperature = temperature };
                @memcpy(seats[1..shape.n], company[0 .. shape.n - 1]);
                var table: Table = .{};
                defer table.deinit();
                try table.seat(&rig.model, seats[0..shape.n]);
                var out: [MAX_LANES]Draft = undefined;
                try draft(testing.allocator, &rig.model, &rig.xfm, table.lanes[0..shape.n], shape.block_rows, shape.block_rows - 1, out[0..shape.n]);
                for (out[1..shape.n]) |*d| d.deinit(testing.allocator);
                if (first) |f| {
                    defer out[0].deinit(testing.allocator);
                    try testing.expectEqualSlices(u32, f.ids, out[0].ids);
                    if (f.path) |p| {
                        try testing.expectEqualSlices(f32, p.conf, out[0].path.?.conf);
                        if (p.q) |q| try testing.expectEqualSlices(f32, q, out[0].path.?.q.?);
                    }
                } else first = out[0];
            }
        };
    }
}

test "dflash lanes: drafts follow the solo proposal and draw exactly the solo's random numbers" {
    try needsGpu();
    const s = mlx.gpuStream();
    for (ARMS) |arm| {
        var rig: Rig = undefined;
        try rig.init(arm);
        defer rig.deinit();
        for (SHAPES) |shape| {
            const drafts = shape.block_rows - 1;
            var table: Table = .{};
            defer table.deinit();
            try table.seat(&rig.model, UNEVEN[0..shape.n]);
            var out: [MAX_LANES]Draft = undefined;
            try draft(testing.allocator, &rig.model, &rig.xfm, table.lanes[0..shape.n], shape.block_rows, drafts, out[0..shape.n]);
            defer for (out[0..shape.n]) |*d| d.deinit(testing.allocator);
            for (table.lanes[0..shape.n], out[0..shape.n], UNEVEN[0..shape.n], 0..) |lane, d, seat, i| {
                var g = Graph.init(testing.allocator, s);
                defer g.deinit();
                const hidden = try soloHidden(&g, &rig, lane, shape.block_rows);
                const logits = try g.adopt(try rig.model.draftLogits(&rig.xfm, try g.sliceAxis(hidden, 1, 1, @intCast(shape.block_rows))));
                try testing.expectEqual(@as(usize, drafts), d.ids.len);
                try testing.expectEqual(arm.selector, d.path != null);
                if (rig.model.selector) |*sel| {
                    var lat = try dflash.lattice(testing.allocator, sel, rig.model.config.selector_top_k, hidden, logits, lane.anchor_id, s);
                    defer lat.deinit(testing.allocator);
                    if (seat.temperature == 0) try expectNearBest(&lat, d.ids);
                    try testing.expectEqualSlices(u32, d.ids, d.path.?.ids);
                    try testing.expectEqual(seat.temperature > 0, d.path.?.q != null);
                } else {
                    const flat = try TinyFix.readF32(logits, testing.allocator, s);
                    defer testing.allocator.free(flat);
                    for (d.ids, 0..) |id, t| {
                        const row = flat[t * TinyFix.VOCAB ..][0..TinyFix.VOCAB];
                        const best = std.mem.max(f32, row);
                        try testing.expect(row[id] >= best - 0.05 * @abs(best));
                    }
                }
                var solo = std.Random.DefaultPrng.init(seat.seed);
                if (arm.selector and seat.temperature > 0) for (0..drafts) |_| {
                    _ = solo.random().float(f32);
                };
                try testing.expectEqual(solo.random().int(u64), table.prngs[i].random().int(u64));
            }
        }
    }
}

fn expectNearBest(lat: *const dflash.Lattice, ids: []const u32) !void {
    var prev: usize = 0;
    for (ids, 0..) |id, t| {
        const cands = lat.cands[t * lat.k ..][0..lat.k];
        const chosen = std.mem.indexOfScalar(i32, cands, @intCast(id)) orelse return error.TestDraftOutsideSoloCandidates;
        var best: f32 = -std.math.inf(f32);
        var mine: f32 = 0;
        for (0..lat.k) |j| {
            const edge = if (t == 0) lat.e0[j] else lat.e[(t - 1) * lat.k * lat.k + prev * lat.k + j];
            const score = lat.unary[t * lat.k + j] + edge;
            best = @max(best, score);
            if (j == chosen) mine = score;
        }
        try testing.expect(mine >= best - 0.05 * @abs(best));
        prev = chosen;
    }
}

fn expectLatticesMatch(sel: *const dflash.Selector, hidden_size: c_int, top_k: u32, s: mlx.mlx_stream) !void {
    const vocab = ops.shape(sel.pred_codebook)[0];
    for ([_]Shape{ .{ .n = 2, .block_rows = 8 }, .{ .n = 4, .block_rows = 4 }, .{ .n = 3, .block_rows = 2 } }) |shape| {
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const n: c_int = @intCast(shape.n);
        const m: c_int = @intCast(shape.block_rows - 1);
        const hidden = try randomBf16(&g, &.{ n, m + 1, hidden_size }, 70);
        const logits = try randomF32(&g, &.{ n, m, vocab }, 71);
        var lanes: [MAX_LANES]Lane = undefined;
        for (lanes[0..shape.n], 0..) |*lane, i| lane.* = .{ .ctx = undefined, .anchor_id = @intCast(5 + 31 * i), .temperature = 0, .rand = undefined };
        const rows = try g.reshape(try g.sliceAxis(hidden, 1, 1, 1 + m), &.{ 1, n * m, hidden_size });
        const all = try latticeLanes(&g, sel, top_k, rows, try g.reshape(logits, &.{ 1, n * m, vocab }), lanes[0..shape.n], shape.block_rows - 1);
        for (lanes[0..shape.n], 0..) |lane, i| {
            const row: c_int = @intCast(i);
            var want = try dflash.lattice(testing.allocator, sel, top_k, try g.sliceAxis(hidden, 0, row, row + 1), try g.sliceAxis(logits, 0, row, row + 1), lane.anchor_id, s);
            defer want.deinit(testing.allocator);
            const got = all.lane(i);
            try testing.expectEqualSlices(f32, want.unary, got.unary);
            try testing.expectEqualSlices(i32, want.cands, got.cands);
            for ([_][]const f32{ want.e0, want.e }, [_][]const f32{ got.e0, got.e }) |w, h| {
                try testing.expectEqual(w.len, h.len);
                for (w, h) |x, y| try testing.expectApproxEqAbs(x, y, 0.02 * @max(1, @abs(x)));
            }
        }
    }
}

test "dflash lanes: one lattice over every lane's rows holds each lane's solo lattice" {
    try needsGpu();
    const s = mlx.gpuStream();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    for ([_]c_int{ 128, 4096 }) |vocab| {
        var proj = try denseLinear(&g, 64, 16, 60);
        defer proj.deinit();
        const sel = dflash.Selector{
            .pred_codebook = try randomBf16(&g, &.{ vocab, 16 }, 61),
            .succ_codebook = try randomBf16(&g, &.{ vocab, 16 }, 62),
            .hidden_projection = proj,
        };
        try expectLatticesMatch(&sel, 64, 4, s);
    }
}

test "dflash lanes: a joined append leaves each context as its own solo append does" {
    try needsGpu();
    const s = mlx.gpuStream();
    const rounds = [_][MAX_LANES]u32{ .{ 5, 0, 8, 1 }, .{ 3, 8, 0, 8 }, .{ 0, 0, 0, 0 }, .{ 8, 8, 8, 8 } };
    for (ARMS) |arm| {
        var rig: Rig = undefined;
        try rig.init(arm);
        defer rig.deinit();
        var joined: Table = .{};
        defer joined.deinit();
        try joined.seat(&rig.model, &UNEVEN);
        var solo: Table = .{};
        defer solo.deinit();
        try solo.seat(&rig.model, &UNEVEN);
        var ctxs: [MAX_LANES]*dflash.DflashCtx = undefined;
        for (&ctxs, &joined.ctxs) |*p, *c| p.* = c;
        const nt = rig.model.config.target_layer_ids.len;
        for (rounds, 0..) |commits, r| {
            var g = Graph.init(testing.allocator, s);
            defer g.deinit();
            const caps = try testCaptures(&g, &rig.model, MAX_LANES, 8, 50 + r);
            try appendContext(testing.allocator, &rig.model, &ctxs, caps[0..nt], &commits);
            for (&solo.ctxs, commits, 0..) |*c, keep, i| {
                if (keep == 0) continue;
                var mine: [16]Array = undefined;
                for (mine[0..nt], caps[0..nt]) |*x, cap| x.* = try g.slice(cap, &.{ @intCast(i), 0, 0 }, &.{ @intCast(i + 1), @intCast(keep), TinyFix.HIDDEN });
                try dflash.appendContext(&rig.model, c, mine[0..nt], c.absLen());
            }
            for (&joined.ctxs, &solo.ctxs) |*got, *want| {
                try testing.expectEqual(want.absLen(), got.absLen());
                for (got.cache.entries, want.cache.entries) |ge, we| {
                    try testing.expect(try relErr(ge.key_view, we.key_view, s) < 0.02);
                    try testing.expect(try relErr(ge.value_view, we.value_view, s) < 0.02);
                }
            }
        }
    }
}

test "dflash lanes: what a group cannot serve is refused by name with every context untouched" {
    try needsGpu();
    const a = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(.{});
    defer rig.deinit();
    const m = &rig.model;
    const x = &rig.xfm;
    var table: Table = .{};
    defer table.deinit();
    try table.seat(m, &UNEVEN);
    const lanes = &table.lanes;
    var out: [MAX_LANES]Draft = undefined;

    try testing.expectError(error.DflashLaneCount, draft(a, m, x, lanes[0..1], 4, 3, out[0..1]));
    try testing.expectError(error.DflashLaneCount, draft(a, m, x, lanes[0..2], 4, 3, out[0..3]));
    try testing.expectError(error.DflashLaneWidth, draft(a, m, x, lanes[0..2], 4, 0, out[0..2]));
    try testing.expectError(error.DflashLaneWidth, draft(a, m, x, lanes[0..2], 4, 4, out[0..2]));
    try testing.expectError(error.DflashLaneWidth, draft(a, m, x, lanes[0..2], Rig.BLOCK + 1, 4, out[0..2]));
    try testing.expectError(error.DflashLaneContext, draft(a, m, x, &.{ lanes[0], lanes[0] }, 4, 3, out[0..2]));

    var fresh = try dflash.DflashCtx.init(a, m, 12);
    defer fresh.deinit();
    var empty = lanes[1];
    empty.ctx = &fresh;
    try testing.expectError(error.DflashLaneContext, draft(a, m, x, &.{ lanes[0], empty }, 4, 3, out[0..2]));

    var g = Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const caps = try testCaptures(&g, m, 2, 4, 80);
    const pair = [_]*dflash.DflashCtx{ lanes[0].ctx, lanes[1].ctx };
    try testing.expectError(error.DflashLaneWidth, appendContext(a, m, &pair, caps[0..2], &.{ 5, 1 }));
    try testing.expectError(error.DflashLaneCount, appendContext(a, m, &pair, caps[0..2], &.{1}));
    try testing.expectError(error.DflashCaptureMissing, appendContext(a, m, &pair, &.{ caps[0], Array{} }, &.{ 1, 1 }));

    m.config.anchor_row_drafts = true;
    try testing.expect(!supported(m));
    try testing.expectError(error.DflashLanesUnsupported, draft(a, m, x, lanes[0..2], 4, 3, out[0..2]));
    try testing.expectError(error.DflashLanesUnsupported, appendContext(a, m, &pair, caps[0..2], &.{ 1, 1 }));
    m.config.anchor_row_drafts = false;
    try testing.expect(supported(m));

    for (table.ctxs[0..table.n], UNEVEN) |*c, seat| try testing.expectEqual(@as(usize, seat.len), c.cache.step);
}

test "dflash lanes: a real drafter's groups of 2, 3 and 4 at the scheduler's block width match its solo forward and lattice" {
    const dir = env.get(.DFLASH2_ASSISTANT_DIR) orelse return error.SkipZigTest;
    try needsGpu();
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    for ([_]u32{ 0, 4 }) |bits| {
        var m = try dflash.loadDflashQuant(io, a, s, std.mem.span(dir), bits);
        defer m.deinit();
        if (bits == 4) _ = try m.tileLaneWeights(.bfloat16, s);
        const seats = [_]Seat{
            .{ .len = 40, .anchor = 1, .seed = 91 },
            .{ .len = 3000, .anchor = 2, .seed = 92 },
            .{ .len = 512, .base = 700, .anchor = 3, .seed = 93 },
            .{ .len = 7, .anchor = 4, .seed = 94 },
        };
        var table: Table = .{};
        defer table.deinit();
        try table.seat(&m, &seats);
        for ([_]usize{ 2, 3, 4 }) |n| {
            const block = dflash_group_plan.widthFor(n, m.config.block_size, m.config.is_causal).?.block;
            var g = Graph.init(a, s);
            defer g.deinit();
            const noise = try randomBf16(&g, &.{ @intCast(n), @intCast(block), @intCast(m.config.hidden_size) }, 95);
            const got = try g.adopt(try forwardBlockLanes(a, &m, table.lanes[0..n], noise));
            for (table.lanes[0..n], 0..) |lane, i| {
                const row: c_int = @intCast(i);
                const want = try g.adopt(try dflash.forwardBlock(&m, lane.ctx, try g.sliceAxis(noise, 0, row, row + 1), lane.ctx.absLen()));
                const err = try relErr(try g.sliceAxis(got, 0, row, row + 1), want, s);
                std.debug.print("[dflash lanes] bits={d} {d}x{d} lane {d}: rel err {e:.2}\n", .{ bits, n, block, i, err });
                try testing.expect(err < 0.05);
            }
        }
        if (m.selector) |*sel| try expectLatticesMatch(sel, @intCast(m.config.hidden_size), m.config.selector_top_k, s);
    }
}
