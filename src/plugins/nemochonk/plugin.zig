//! Mistral 5 / NemoChonk (`mistral_large5`, Nano 95B-A7B & Flash 422B-A24B) in-tree model plugin:
//! Wide Residual streams (S=3) + GDP Linear Attention (`M`) + NoPE DSA Sparse MQA (`*`) + Dense Clamped-ReLU² FFN (`-`)
//! + Shortcut Latent MoE (`E`). Loads raw Mistral consolidated checkpoints (`params.json` + packed OCP MXFP4 experts)
//! and adapted HF/MLX packs (`config.json`).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const bf16_head = @import("../../sdk/blocks/linear/bf16_head_cuda.zig");
const qmatmulBits = @import("../../sdk/blocks/linear/qmatmul.zig").qmatmulBits;
const gatherQuantizedRows = @import("../../sdk/blocks/embedding.zig").gatherQuantizedRows;
const spliceVisionRows = @import("../../sdk/vision/splice.zig").spliceVisionRows;
const tp = @import("tp.zig");
const wide = @import("wide_residual.zig");
const weights_mod = @import("weights.zig");
const gdp = @import("gdp.zig");
const dsa = @import("dsa.zig");
const moe = @import("moe.zig");
pub const vision = @import("vision.zig");
pub const mtp = @import("mtp.zig");
pub const kernels = @import("kernels.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &config.bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &config.layout },
    .media = &.{ .tower = &vision.tower, .prepare = &vision.prepare, .placeholder_rows = &vision.placeholderRows },
    .weights = &.{ .keep_key = &weights_mod.keepKey },
    .spec = &.{ .trunk_weight = &trunkWeight, .head = &mtp.hooks },
    .shed_bytes = &shedBytes,
    .dist = &.{
        .plan = &@import("../../sdk/bases/span.zig").planByEngine,
        .serve = &servePipeline,
        .supports_tensor = &config.supportsTensor,
        .supports_pipeline = &supportsPipeline,
    },
};

fn supportsPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

fn servePipeline(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
    return .refuse(.unsupported, "nemochonk: pipeline unsupported");
}

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Array = mlx.mlx_array;

pub const Model = struct {
    cfg: config.Config,
    rank: tp.Rank = .{},
    caps: abi.Caps,
    s: mlx.mlx_stream,
    w: weights_mod.TrunkWeights,
    /// Pre-transposed `[H, V]` dense head view when `lm_head` is dense.
    lm_head_t: Array = .{},
    vision: ?vision.VisionTower = null,
    mtp: ?mtp.MtpHead = null,
    mtp_ready: bool = false,

    pub fn deinit(self: *Model) void {
        if (self.mtp) |*h| h.deinit();
        if (self.vision) |*v| v.deinit();
        if (self.lm_head_t.ctx != null) _ = mlx.mlx_array_free(self.lm_head_t);
        self.w.deinit();
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        return null;
    };
}

pub fn loadModel(ctx: *const abi.LoadCtx) !*Model {
    var cfg = config.of(ctx.parsed).*;
    const rank = try tp.fromLoadCtx(ctx);
    if (rank.active()) try config.checkTensor(&cfg, rank.world_size);
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    var tw = try weights_mod.loadTrunk(ctx, &cfg, rank);
    errdefer tw.deinit();
    // The host rechecks tensor support on the whole Parsed after load.
    if (rank.active()) {
        if (cfg.gdpLayerCount() > 0) cfg.gdp_num_heads /= rank.world_size;
        if (cfg.dsaLayerCount() > 0) cfg.num_attention_heads /= rank.world_size;
    }

    // Prepare transposed dense LM head view when not taking the fused BF16->FP32 Metal kernel path
    // (avoids allocating a 3.22 GB FP32 copy of `[262144, 3072]` BF16 weights on Nano 95B GPU loads).
    const use_fused_bf16_head = tw.lm_head.s.ctx == null and cfg.unemb_logits_in_fp32 and
        mlx.streamIsGpu(s) and mlx.mlx_array_dtype(tw.lm_head.w) == .bfloat16;
    const lm_head_t: Array = if (tw.lm_head.s.ctx == null and !use_fused_bf16_head) blk: {
        var ht = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ht);
        try mlx.check(mlx.mlx_transpose_axes(&ht, tw.lm_head.w, &[_]c_int{ 1, 0 }, 2, s));
        if (cfg.unemb_logits_in_fp32 and mlx.mlx_array_dtype(ht) != .float32) {
            var hf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(hf);
            try mlx.check(mlx.mlx_astype(&hf, ht, .float32, s));
            try mlx.check(mlx.mlx_array_eval(hf));
            _ = mlx.mlx_array_free(ht);
            break :blk hf;
        }
        try mlx.check(mlx.mlx_array_eval(ht));
        break :blk ht;
    } else .{};
    errdefer if (lm_head_t.ctx != null) {
        _ = mlx.mlx_array_free(lm_head_t);
    };
    if (cfg.unemb_logits_in_fp32) try f32HeadScales(&tw, s);

    // Rank zero encodes for the group; the host brings every rank the rows.
    var vt = if (rank.rank != 0) null else try vision.VisionTower.load(ctx, &cfg);
    errdefer if (vt) |*v| v.deinit();

    var mh = if (rank.active() and !config.rankHead(ctx.parsed)) null else try mtp.MtpHead.load(ctx, config.of(ctx.parsed), rank);
    errdefer if (mh) |*h| h.deinit();
    if (mh == null) {
        tw.draft_head.deinit();
        tw.draft_head = .{};
    }

    const m = try gpa.create(Model);
    m.* = .{ .cfg = cfg, .rank = rank, .caps = ctx.parsed.caps, .s = s, .w = tw, .lm_head_t = lm_head_t, .vision = vt, .mtp = mh };
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.deinit();
    gpa.destroy(m);
}

fn shedBytes(mp: *anyopaque) callconv(.c) u64 {
    const m: *const Model = @ptrCast(@alignCast(mp));
    return m.w.shed;
}

fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const head = if (m.rank.active()) &m.w.draft_head else &m.w.lm_head;
    if (m.rank.active() and head.w.ctx == null) return Verdict.refuse(.unsupported, "nemochonk tensor: drafters unsupported");
    const l = switch (which) {
        .embed => &m.w.embed,
        .head => head,
    };
    if (l.w.ctx == null) return Verdict.refuse(.unsupported, "nemochonk: missing trunk weight");
    out.* = .{ .w = .{ .ctx = l.w.ctx }, .scales = .{ .ctx = l.s.ctx }, .biases = .{ .ctx = l.b.ctx } };
    if (l.s.ctx != null) {
        out.bits = @intCast(l.bits);
        out.group_size = l.group_size;
    }
    return .ok;
}

pub fn embedIds(sc: *Scope, m: *const Model, ids: Array) !Array {
    if (m.w.embed.s.ctx != null) {
        const y = try gatherQuantizedRows(sc.s, m.w.embed.w, m.w.embed.s, m.w.embed.b, ids, m.w.embed.group_size, m.w.embed.bits, m.w.embed.mode, .{}, .{ .value = m.w.act_dtype, .has_value = true });
        return sc.keep(y);
    }
    return sc.take(m.w.embed.w, ids);
}

/// An affine head's scales and biases in f32: MLX's quantized matmul rounds through their dtype, so bf16 ones
/// cannot give the f32 logits `unemb_logits_in_fp32` asks for, whatever the activation dtype.
pub fn f32HeadScales(tw: *weights_mod.TrunkWeights, s: mlx.mlx_stream) !void {
    if (tw.lm_head_tied or tw.lm_head.s.ctx == null or mlx.mlx_array_dtype(tw.lm_head.s) == .uint8) return;
    inline for (.{ &tw.lm_head.s, &tw.lm_head.b }) |p| if (p.ctx != null) {
        var f = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, p.*, .float32, s));
        try mlx.check(mlx.mlx_array_eval(f));
        _ = mlx.mlx_array_free(p.*);
        p.* = f;
    };
}

pub fn projectLmHead(sc: *Scope, m: *const Model, hidden_2d: Array) !Array {
    if (m.w.lm_head.s.ctx != null) {
        const y = try qmatmulBits(hidden_2d, m.w.lm_head.w, m.w.lm_head.s, m.w.lm_head.b, m.w.lm_head.bits, m.w.lm_head.group_size, m.w.lm_head.mode, sc.s);
        const kept = try sc.keep(y);
        return if (m.cfg.unemb_logits_in_fp32 and mlx.mlx_array_dtype(kept) != .float32) sc.astype(kept, .float32) else kept;
    }
    if (m.cfg.unemb_logits_in_fp32) {
        if (try bf16_head.project(sc, hidden_2d, m.w.lm_head.w)) |logits| return logits;
    }
    if (m.lm_head_t.ctx == null) {
        return kernels.lmHeadBf16F32(sc, hidden_2d, m.w.lm_head.w);
    }
    const w_dt = mlx.mlx_array_dtype(m.lm_head_t);
    const h_in = if (mlx.mlx_array_dtype(hidden_2d) == w_dt) hidden_2d else try sc.astype(hidden_2d, w_dt);
    return sc.matmul(h_in, m.lm_head_t);
}

/// Optional per-block intermediate capture for parity tests.
pub const DebugTrace = struct {
    mixer_outs: []Array = &.{},
    ffn_outs: []Array = &.{},
    streams: []Array = &.{},
};

pub const LayerCapture = struct {
    ids: []const u32 = &.{},
    out: []abi.Array = &.{},
};

/// Share projections across slots, keeping recurrence and attention history private.
pub fn forwardRows(
    sc: *Scope,
    m: *const Model,
    ids: Array,
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    positions: []const u32,
    eval_every: u32,
    media: Array,
    media_offset: u32,
    capture_verify: bool,
    layer_capture: LayerCapture,
    trace: ?*DebugTrace,
) !Array {
    return forwardRowsTree(sc, m, ids, ops, caches, positions, eval_every, media, media_offset, capture_verify, .{}, layer_capture, trace);
}

pub fn forwardRowsTree(
    sc: *Scope,
    m: *const Model,
    ids: Array,
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    positions: []const u32,
    eval_every: u32,
    media: Array,
    media_offset: u32,
    capture_verify: bool,
    tree: abi.Tree,
    layer_capture: LayerCapture,
    trace: ?*DebugTrace,
) !Array {
    const cfg = &m.cfg;
    var emb = try embedIds(sc, m, ids); // [B, T, H]
    if (media.ctx != null) {
        const img_id: u32 = if (cfg.vision) |v| v.image_token_id else return error.MissingVisionConfig;
        const media_3d = blk: {
            const msh = mlx.getShape(media);
            if (msh.len == 2) break :blk try sc.reshape(media, &.{ 1, msh[0], msh[1] });
            break :blk media;
        };
        const spliced = try spliceVisionRows(sc.out(emb), ids, media_3d, img_id, 0, 0, media_offset, sc.s);
        emb = try sc.keep(spliced);
    }
    const f32_parts = tp.f32Parts(m.rank, emb);
    var r_streams = try wide.initStreams(sc, emb, cfg.num_residual_streams, cfg.residual_in_fp32);

    var stack_parts: [64]Array = undefined;
    var stack_topk: [64]?Array = undefined;
    const parts = if (caches.len <= stack_parts.len) stack_parts[0..caches.len] else try sc.a.alloc(Array, caches.len);
    defer if (caches.len > stack_parts.len) sc.a.free(parts);
    const topk = if (caches.len <= stack_topk.len) stack_topk[0..caches.len] else try sc.a.alloc(?Array, caches.len);
    defer if (caches.len > stack_topk.len) sc.a.free(topk);
    @memset(topk, null);
    defer for (topk) |idx| {
        if (idx) |st| _ = mlx.mlx_array_free(st);
    };

    for (m.w.blocks, 0..) |*blk, bi| {
        const spec = cfg.blocks[bi];
        const li: u32 = @intCast(bi);

        // 1. Pre-mixer read(s) from R (CRITICAL: Shortcut MoE reads pre-mixer R!).
        const mixer_in = try wide.readNormed(sc, r_streams, &blk.attn_conn.readout, blk.attn_norm, cfg.rms_norm_eps);
        const shortcut_in: ?Array = switch (blk.ffn) {
            .moe => |*mw| try wide.readNormed(sc, r_streams, &mw.shortcut_read, mw.shortcut_norm, cfg.rms_norm_eps),
            else => null,
        };

        // 2. Mixer (GDP or DSA Sparse MQA).
        const partial = switch (blk.mixer) {
            .gdp => |*gw| try gdp.forwardTree(sc, cfg, gw, mixer_in, ops, caches, li, capture_verify, tree, parts, f32_parts),
            .dsa => |*dw| try dsa.forwardTree(sc, cfg, spec, dw, mixer_in, ops, caches, li, positions, tree, topk, parts, f32_parts),
        };
        const mixer_out = try tp.sum(m.rank, sc, partial, if (f32_parts) mixer_in else null);
        if (trace) |tr| if (bi < tr.mixer_outs.len) {
            tr.mixer_outs[bi] = sc.out(mixer_out);
        };

        // 3. Mixer residual write.
        r_streams = try wide.write(sc, r_streams, mixer_out, &blk.attn_conn);

        // 4. Optional FFN (Dense or Shortcut Latent MoE).
        switch (blk.ffn) {
            .none => {},
            .dense => |*df| {
                const ffn_in = try wide.readNormed(sc, r_streams, &blk.ffn_conn.readout, blk.ffn_norm, cfg.rms_norm_eps);
                const dense = try moe.forwardDense(sc, df, ffn_in, cfg.activation_tanh_clamp_scale, f32_parts);
                const ffn_out = try tp.sum(m.rank, sc, dense, if (f32_parts) ffn_in else null);
                if (trace) |tr| if (bi < tr.ffn_outs.len) {
                    tr.ffn_outs[bi] = sc.out(ffn_out);
                };
                r_streams = try wide.write(sc, r_streams, ffn_out, &blk.ffn_conn);
            },
            .moe => |*mw| {
                const ffn_in = try wide.readNormed(sc, r_streams, &blk.ffn_conn.readout, blk.ffn_norm, cfg.rms_norm_eps);
                const ffn_out = try moe.forwardMoeRank(sc, cfg, mw, shortcut_in.?, ffn_in, m.rank);
                if (trace) |tr| if (bi < tr.ffn_outs.len) {
                    tr.ffn_outs[bi] = sc.out(ffn_out);
                };
                r_streams = try wide.write(sc, r_streams, ffn_out, &blk.ffn_conn);
            },
        }
        if (trace) |tr| if (bi < tr.streams.len) {
            tr.streams[bi] = sc.out(r_streams);
        };

        if (layer_capture.ids.len > 0) {
            for (layer_capture.ids, layer_capture.out) |cid, *dst| {
                if (cid == li) {
                    const ro = if (bi + 1 < m.w.blocks.len) &m.w.blocks[bi + 1].attn_conn.readout else &m.w.final_read;
                    const tap = try wide.readMix(sc, r_streams, ro, m.w.act_dtype);
                    dst.* = .{ .ctx = sc.out(tap).ctx };
                }
            }
        }

        if (eval_every > 0 and ((bi + 1) % eval_every == 0 or bi + 1 == m.w.blocks.len)) {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_vector_array_append_value(vec, r_streams);
            for (layer_capture.out) |cap| if (cap.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = cap.ctx });
            };
            for (caches) |cache| for (0..bi + 1) |k| {
                const c = ops.state(cache, @intCast(k), .conv);
                if (c.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = c.ctx });
                const ss = ops.state(cache, @intCast(k), .ssm);
                if (ss.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = ss.ctx });
            };
            try mlx.check(mlx.mlx_eval(vec));
            // Evaluated handles keep their buffers pinned, so the boundary must release them: a
            // chunk's activations stay one block's working set, not the whole model's.
            sc.releaseExcept(&.{r_streams});
        }
    }

    return wide.readNormed(sc, r_streams, &m.w.final_read, m.w.final_norm, cfg.rms_norm_eps);
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.rank.active()) {
        if (f.mode == .batched_rows and f.rows > 1) return Verdict.refuse(.unsupported, "nemochonk tensor: batched verify unsupported");
        if (f.caches.len > 1 or f.slots.len > 1) return Verdict.refuse(.unsupported, "nemochonk tensor: multiple slots unsupported");
    }
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "nemochonk: forward mode not declared");
    if (f.capture_layers.len > 0 and out.captured == null) return Verdict.refuse(.failed, "nemochonk: capture_layers without output buffer");
    if (out.captured) |caps| @memset(caps[0..f.capture_layers.len], .{});
    const ops = f.cache_ops orelse return Verdict.refuse(.failed, "nemochonk: cache_ops required");
    const slots = f.caches.len;
    if (slots == 0 or f.rows == 0 or f.positions.len != slots) return Verdict.refuse(.failed, "nemochonk: invalid slot geometry");
    if (slots > 1 and f.media.ctx != null) return Verdict.refuse(.unsupported, "nemochonk: batched media unsupported");
    if (f.ids.ctx == null) {
        const toks = f.tokens.slice();
        if (toks.len != f.rows * slots) return Verdict.refuse(.failed, "nemochonk: tokens are not rows x slots");
        for (toks) |tid| if (tid >= m.cfg.vocab_size) return Verdict.refuse(.failed, "nemochonk: token id past vocabulary");
    }
    runForward(m, f, ops, out) catch |e| {
        if (out.logits.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
            out.logits = .{};
        }
        if (out.hidden.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            out.hidden = .{};
        }
        if (out.captured) |caps| for (caps[0..f.capture_layers.len]) |*cap| if (cap.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = cap.ctx });
            cap.* = .{};
        };
        return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    };
    return .ok;
}

fn runForward(m: *const Model, f: *const abi.Forward, ops: *const abi.CacheOps, out: *abi.ForwardOut) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const rows: c_int = @intCast(f.rows);
    const hidden_dim: c_int = @intCast(m.cfg.hidden_size);
    const slots = f.caches.len;

    const shape = [_]c_int{ @intCast(slots), rows };
    const ids_in = if (f.ids.ctx != null) blk: {
        const dev: Array = .{ .ctx = f.ids.ctx };
        break :blk if (std.mem.eql(c_int, mlx.getShape(dev), &shape)) dev else try sc.reshape(dev, &shape);
    } else try sc.keep(mlx.mlx_array_new_data(f.tokens.slice().ptr, &shape, 2, .uint32));
    // forwardRows' eval boundaries release this scope's items, so the ids hold an
    // out-of-scope handle, freed here.
    const ids = sc.out(ids_in);
    defer _ = mlx.mlx_array_free(ids);
    const media: Array = if (slots == 1) .{ .ctx = f.media.ctx } else .{};
    // The engine sends grouped verification as a multi-row batched forward.
    const capture = f.mode == .verify or (f.mode == .batched_rows and rows > 1) or (f.tree.table.ctx != null);
    const lc: LayerCapture = if (f.capture_layers.len > 0)
        .{ .ids = f.capture_layers.slice(), .out = out.captured.?[0..f.capture_layers.len] }
    else
        .{};
    const hidden = try forwardRowsTree(&sc, m, ids, ops, f.caches.slice(), f.positions.slice(), f.eval_every, media, f.media_offset, capture, f.tree, lc, null);
    if (f.logits != .none) {
        const selected = if (f.logits == .last_row and rows > 1) try sc.slice(hidden, 1, rows - 1, rows) else hidden;
        const logits = try projectLmHead(&sc, m, try sc.reshape(selected, &.{ -1, hidden_dim }));
        out.logits = .{ .ctx = sc.out(try tp.gather(m.rank, &sc, logits)).ctx };
    }
    if (f.want_hidden or (m.rank.rank != 0 and f.logits == .none)) out.hidden = .{ .ctx = sc.out(hidden).ctx };
}

/// Tiny synthetic consolidated NemoChonk pack for the plugin conformance suite:
/// `hybrid_layer_pattern = "M-*E"` (2 blocks: GDP + Dense, DSA(full) + Shortcut Latent MoE with dense experts).
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return fixtureReps(a, 1);
}

/// The conformance pack's pattern repeated `reps` times: a deep stack makes the blocks a forward
/// pins between its eval boundaries dominate that forward's peak.
pub fn fixtureReps(a: std.mem.Allocator, reps: u32) !sdk.fixture.Fixture {
    return fixtureWith(a, reps, .dense);
}

pub const FixtureFormat = enum { dense, mxfp4, bf16_mxfp4 };

pub fn fixtureWith(a: std.mem.Allocator, reps: u32, comptime format: FixtureFormat) !sdk.fixture.Fixture {
    return fixtureFiles(a, reps, format, .none);
}

/// `hits`: the head adds the token's embedding to the trunk's row, so the trunk takes some of its drafts.
pub const FixtureHead = enum { none, random, hits };

/// The conformance pack with an MTP head.
pub fn fixtureMtp(a: std.mem.Allocator, comptime format: FixtureFormat, head: FixtureHead) !sdk.fixture.Fixture {
    return fixtureFiles(a, 1, format, head);
}

fn fixtureFiles(a: std.mem.Allocator, reps: u32, comptime format: FixtureFormat, head: FixtureHead) !sdk.fixture.Fixture {
    const mxfp4 = format != .dense;
    var t = try fixtureTensorsReps(a, reps, mxfp4);
    if (head != .none) try addFixtureMtp(&t, mxfp4, head);
    if (format == .bf16_mxfp4) for (t.list.items) |*e| {
        if (e.dtype != .F32) continue;
        const words = try a.alloc(u16, e.bytes.len / 4);
        for (words, std.mem.bytesAsSlice(f32, e.bytes)) |*w, v| w.* = @import("../../sdk/testing/kernel_contract/spec.zig").toBf16(v);
        e.dtype = .BF16;
        e.bytes = std.mem.sliceAsBytes(words);
    };
    const cfg = try fixtureConfigFor(a, reps, mxfp4);
    return .{ .files = try a.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = if (head != .none) try std.mem.concat(a, u8, &.{ fixture_mtp_config, cfg[1..] }) else cfg },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
    }) };
}

/// The conformance pack's tensors, in Mistral's consolidated layout.
pub fn fixtureTensors(a: std.mem.Allocator) !sdk.tensors.Tensors {
    return fixtureTensorsReps(a, 1, false);
}

fn fixtureTensorsReps(a: std.mem.Allocator, reps: u32, comptime mxfp4: bool) !sdk.tensors.Tensors {
    const V = 64;
    const H = 64;
    const INTER = 128;
    const N_HEADS = if (mxfp4) 4 else 2;
    const HD = 32;
    const GDP_H = N_HEADS;
    const GDP_DK = 32;
    const GDP_DV = 16;
    const KHH = 3;
    const CONV_W = 4;
    const IDX_H = 2;
    const IDX_D = 32;
    const E = 4;
    const MOE_INTER = if (mxfp4) 128 else 32;
    const LATENT = 32;
    const S = 3;

    var t = sdk.tensors.Tensors.init(a, 41);
    try t.rand("tok_embeddings.weight", .{}, &.{ V, H }, .F32, 0.4);
    try t.rand("output.weight", .{}, &.{ V, H }, .F32, 0.2);
    try t.fill("norm.weight", .{}, &.{H}, .F32, 1.0);
    try t.fill("wide_residual_readout.read_logit", .{}, &.{S}, .F32, 0.0);

    for (0..reps) |r| {
        // Per repetition: sublayer +0 = M (GDP), +1 = - (Dense FFN), +2 = * (DSA full) with
        // +3 = E (Shortcut Latent MoE, MXFP4 experts) co-located under layers.(+2.*).
        const li_gdp: u32 = @intCast(4 * r);
        const li_ffn = li_gdp + 1;
        const li_dsa = li_gdp + 2;
        try t.fill("layers.{d}.attention_norm.weight", .{li_gdp}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.attention_connection.reader.read_logit", .{li_gdp}, &.{S}, .F32, 0.0);
        try t.fill("layers.{d}.attention_connection.writer.write_logit", .{li_gdp}, &.{S}, .F32, 0.0);
        try t.fill("layers.{d}.attention_connection.writer.discount.retention_logit", .{li_gdp}, &.{S}, .F32, 1.0);
        try t.rand("layers.{d}.attention.wq.weight", .{li_gdp}, &.{ GDP_H * GDP_DK, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.wk.weight", .{li_gdp}, &.{ GDP_H * KHH * GDP_DK, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.wv.weight", .{li_gdp}, &.{ GDP_H * KHH * GDP_DV, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.wo_gate.weight", .{li_gdp}, &.{ GDP_H * GDP_DV, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.wo.weight", .{li_gdp}, &.{ H, GDP_H * GDP_DV }, .F32, 0.1);
        try t.rand("layers.{d}.attention.w_decay.weight", .{li_gdp}, &.{ GDP_H, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.w_beta.weight", .{li_gdp}, &.{ GDP_H * KHH, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.q_conv1d.weight", .{li_gdp}, &.{ GDP_H * GDP_DK, CONV_W }, .F32, 0.2);
        try t.rand("layers.{d}.attention.k_conv1d.weight", .{li_gdp}, &.{ GDP_H * KHH * GDP_DK, CONV_W }, .F32, 0.2);
        try t.rand("layers.{d}.attention.v_conv1d.weight", .{li_gdp}, &.{ GDP_H * KHH * GDP_DV, CONV_W }, .F32, 0.2);
        try t.fill("layers.{d}.attention.decay.A_log", .{li_gdp}, &.{GDP_H}, .F32, -1.0);
        try t.fill("layers.{d}.attention.decay.dt_bias", .{li_gdp}, &.{GDP_H}, .F32, 0.5);
        try t.fill("layers.{d}.attention.o_norm.weight", .{li_gdp}, &.{GDP_H * GDP_DV}, .F32, 1.0);

        try t.fill("layers.{d}.ffn_norm.weight", .{li_ffn}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.ffn_connection.reader.read_logit", .{li_ffn}, &.{S}, .F32, 0.0);
        try t.fill("layers.{d}.ffn_connection.writer.write_logit", .{li_ffn}, &.{S}, .F32, 0.0);
        try t.fill("layers.{d}.ffn_connection.writer.discount.retention_logit", .{li_ffn}, &.{S}, .F32, 1.0);
        try t.rand("layers.{d}.ffn.ffn.w1.weight", .{li_ffn}, &.{ INTER, H }, .F32, 0.1);
        try t.rand("layers.{d}.ffn.ffn.w2.weight", .{li_ffn}, &.{ H, INTER }, .F32, 0.1);

        try t.fill("layers.{d}.attention_norm.weight", .{li_dsa}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.attention_connection.reader.read_logit", .{li_dsa}, &.{S}, .F32, 0.0);
        try t.fill("layers.{d}.attention_connection.writer.write_logit", .{li_dsa}, &.{S}, .F32, 0.0);
        try t.fill("layers.{d}.attention_connection.writer.discount.retention_logit", .{li_dsa}, &.{S}, .F32, 1.0);
        try t.rand("layers.{d}.attention.wq.weight", .{li_dsa}, &.{ N_HEADS * HD, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.wk.weight", .{li_dsa}, &.{ HD, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.wv.weight", .{li_dsa}, &.{ HD, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.wo.weight", .{li_dsa}, &.{ H, N_HEADS * HD }, .F32, 0.1);
        try t.fill("layers.{d}.attention.indexer.q_input_norm.weight", .{li_dsa}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.attention.indexer.q_input_norm.bias", .{li_dsa}, &.{H}, .F32, 0.0);
        try t.rand("layers.{d}.attention.indexer.wq_b.weight", .{li_dsa}, &.{ IDX_H * IDX_D, H }, .F32, 0.1);
        try t.rand("layers.{d}.attention.indexer.wk.weight", .{li_dsa}, &.{ IDX_D, H }, .F32, 0.1);
        try t.fill("layers.{d}.attention.indexer.k_norm.weight", .{li_dsa}, &.{IDX_D}, .F32, 1.0);
        try t.fill("layers.{d}.attention.indexer.k_norm.bias", .{li_dsa}, &.{IDX_D}, .F32, 0.0);
        try t.rand("layers.{d}.attention.indexer.weights_proj.weight", .{li_dsa}, &.{ IDX_H, H }, .F32, 0.1);

        try t.fill("layers.{d}.ffn_norm.weight", .{li_dsa}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.ffn_connection.reader.read_logit", .{li_dsa}, &.{S}, .F32, 0.0);
        try t.fill("layers.{d}.ffn_connection.writer.write_logit", .{li_dsa}, &.{S}, .F32, 0.0);
        try t.fill("layers.{d}.ffn_connection.writer.discount.retention_logit", .{li_dsa}, &.{S}, .F32, 1.0);
        try t.fill("layers.{d}.shortcut_moe_pre_norm.weight", .{li_dsa}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.shortcut_moe_reader.read_logit", .{li_dsa}, &.{S}, .F32, 0.0);
        try t.rand("layers.{d}.gate.weight", .{li_dsa}, &.{ E, H }, .F32, 0.2);
        try t.fill("layers.{d}.router_biases", .{li_dsa}, &.{E}, .F32, 0.0);
        try t.rand("layers.{d}.routed_expert_down_proj.weight", .{li_dsa}, &.{ LATENT, H }, .F32, 0.1);
        try t.fill("layers.{d}.routed_expert_norm.weight", .{li_dsa}, &.{LATENT}, .F32, 1.0);
        try t.rand("layers.{d}.routed_expert_up_proj.weight", .{li_dsa}, &.{ H, LATENT }, .F32, 0.1);
        try t.rand("layers.{d}.shared_experts.w1.weight", .{li_dsa}, &.{ MOE_INTER, H }, .F32, 0.1);
        try t.rand("layers.{d}.shared_experts.w2.weight", .{li_dsa}, &.{ H, MOE_INTER }, .F32, 0.1);
        for (0..E) |e| {
            if (mxfp4) {
                inline for (.{ "w1", "w2" }, .{ MOE_INTER, LATENT }, .{ LATENT, MOE_INTER }) |name, rows, cols| {
                    const words = try a.alloc(u8, rows * cols / 2);
                    t.prng.random().bytes(words);
                    const scales = try a.alloc(u8, rows * cols / 32);
                    for (scales) |*v| v.* = t.prng.random().intRangeAtMost(u8, 120, 123);
                    try t.put("layers.{d}.experts.{d}." ++ name ++ ".weight", .{ li_dsa, e }, .U8, &.{ rows, cols / 2 }, words);
                    try t.put("layers.{d}.experts.{d}." ++ name ++ ".weight_scale", .{ li_dsa, e }, .U8, &.{ rows, cols / 32 }, scales);
                }
                continue;
            }
            try t.rand("layers.{d}.experts.{d}.w1.weight", .{ li_dsa, e }, &.{ MOE_INTER, LATENT }, .F32, 0.1);
            try t.rand("layers.{d}.experts.{d}.w2.weight", .{ li_dsa, e }, &.{ LATENT, MOE_INTER }, .F32, 0.1);
        }
    }

    return t;
}

pub const fixture_mtp_config =
    \\{"mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"shortcut_moe":true,"nope":"nope",
    \\"dsa":{"topk":4,"n_heads":2,"head_dim":32,"norm_eps":1e-6,"sharing":null}},
;

/// The MTP layer's tensors, consolidated name -> mlx-lm name (experts aside).
pub const fixture_mtp_names = .{
    .{ "attention_norm.weight", "input_layernorm.weight" },
    .{ "attention.wq.weight", "self_attn.q_proj.weight" },
    .{ "attention.wk.weight", "self_attn.k_proj.weight" },
    .{ "attention.wv.weight", "self_attn.v_proj.weight" },
    .{ "attention.wo.weight", "self_attn.o_proj.weight" },
    .{ "attention.indexer.q_input_norm.weight", "self_attn.indexer.q_input_norm.weight" },
    .{ "attention.indexer.q_input_norm.bias", "self_attn.indexer.q_input_norm.bias" },
    .{ "attention.indexer.k_norm.weight", "self_attn.indexer.k_norm.weight" },
    .{ "attention.indexer.k_norm.bias", "self_attn.indexer.k_norm.bias" },
    .{ "attention.indexer.wq_b.weight", "self_attn.indexer.wq_b.weight" },
    .{ "attention.indexer.wk.weight", "self_attn.indexer.wk.weight" },
    .{ "attention.indexer.weights_proj.weight", "self_attn.indexer.weights_proj.weight" },
    .{ "ffn_norm.weight", "post_attention_layernorm.weight" },
    .{ "shortcut_moe_pre_norm.weight", "shortcut_pre_norm.weight" },
    .{ "gate.weight", "mlp.gate.weight" },
    .{ "router_biases", "mlp.router_biases" },
    .{ "routed_expert_down_proj.weight", "mlp.routed_expert_down_proj.weight" },
    .{ "routed_expert_norm.weight", "mlp.routed_expert_norm.weight" },
    .{ "routed_expert_up_proj.weight", "mlp.routed_expert_up_proj.weight" },
    .{ "shared_experts.w1.weight", "mlp.shared_experts.w1.weight" },
    .{ "shared_experts.w2.weight", "mlp.shared_experts.w2.weight" },
};

/// A consolidated MTP head on the fixture: its layer reuses block 1's weights, its projection and norms are its own.
pub fn addFixtureMtp(t: *sdk.tensors.Tensors, mxfp4: bool, head: FixtureHead) !void {
    if (head == .hits) {
        const w = try t.a.alloc(f32, 64 * 128);
        for (w, 0..) |*v, i| v.* = if (i % 64 == i / 128) 1 else 0;
        try t.values("mtp_linear.weight", .{}, &.{ 64, 128 }, .F32, w);
    } else try t.rand("mtp_linear.weight", .{}, &.{ 64, 128 }, .F32, 0.1);
    inline for (.{ "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight" }) |name| {
        if (head == .hits) try t.fill(name, .{}, &.{64}, .F32, 1) else try t.rand(name, .{}, &.{64}, .F32, 0.3);
    }
    inline for (fixture_mtp_names) |n| try t.alias("mtp_layers.0." ++ n[0], .{}, "layers.2." ++ n[0]);
    for (0..4) |e| inline for (.{ "w1", "w2" }) |p| inline for (.{ "weight", "weight_scale" }, .{ true, mxfp4 }) |leaf, stored| if (stored) {
        var src_buf: [64]u8 = undefined;
        try t.alias("mtp_layers.0.experts.{d}." ++ p ++ "." ++ leaf, .{e}, try std.fmt.bufPrint(&src_buf, "layers.2.experts.{d}." ++ p ++ "." ++ leaf, .{e}));
    };
}

/// The fixture config with `hybrid_layer_pattern = "M-*E"` and its indexer sharing repeated
/// `reps` times (`n_layers = 4 * reps`).
pub fn fixtureConfig(a: std.mem.Allocator, reps: u32) ![]const u8 {
    return fixtureConfigFor(a, reps, false);
}

fn fixtureConfigFor(a: std.mem.Allocator, reps: u32, comptime mxfp4: bool) ![]const u8 {
    const heads = if (mxfp4) 4 else 2;
    var pattern: std.ArrayList(u8) = .empty;
    defer pattern.deinit(a);
    var sharing: std.ArrayList(u8) = .empty;
    defer sharing.deinit(a);
    for (0..reps) |_| {
        try pattern.appendSlice(a, "M-*E");
        if (sharing.items.len != 0) try sharing.append(a, ',');
        try sharing.appendSlice(a, "off,off,full,off");
    }
    return std.fmt.allocPrint(a,
        \\{{"model_type":"mistral_large5","dim":64,"hidden_dim":128,"n_layers":{d},"vocab_size":64,
        \\"n_heads":{d},"n_kv_heads":1,"head_dim":32,"norm_eps":1e-5,"max_position_embeddings":4096,
        \\"tied_embeddings":false,"nope":"nope","layer_naming_convention":"megatron","ffn_type":"squared_relu",
        \\"squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,"hybrid_layer_pattern":"{s}",
        \\"gdp":{{"n_qk_heads":{d},"n_v_heads":{d},"qk_head_dim":32,"v_head_dim":16,"conv_kernel_size":4,"num_householder":3,"output_gate":"mamba2","decay":{{"activation":"softplus","lower_bound":null}}}},
        \\"dsa":{{"topk":4,"n_heads":2,"head_dim":32,"norm_eps":1e-6,"sharing":"{s}"}},
        \\"moe":{{"num_experts":4,"num_experts_per_tok":2,"expert_hidden_dim":{d},"expert_latent_dim":32,"num_shared_experts":1,"routed_scale":3.16,"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score","shortcut_moe_pos1":true,"expert_latent_rms_norm":true}},
        \\"residual":{{"wide_residual":{{"num_residuals":3,"retention":{{"max_forget":0.1}}}}}}}}
    , .{ 4 * reps, heads, pattern.items, heads, heads, sharing.items, if (mxfp4) 128 else 32 });
}

// ── tests ──

test "nemochonk: the table tells the engine what the load shed" {
    var m: Model = undefined;
    m.w = .{ .shed = 31 << 30 };
    try std.testing.expectEqual(@as(u64, 31 << 30), table.shedOf().?(&m));
}

test {
    _ = config;
    _ = kernels;
    _ = @import("compact.zig");
    _ = @import("proof_test.zig");
}
