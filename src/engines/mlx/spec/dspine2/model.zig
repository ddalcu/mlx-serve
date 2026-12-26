//! The DSpine2 block-drafter sidecar as the engine holds it: the packed
//! weights (`weights.zig`), the checkpoint config, the trunk facts recorded at
//! bind time, and the target vocabulary tables the draft graph reads
//! (`emb`, `lm_head`, dense bf16 `[V,H]`).
//!
//! `loadDspine2` parses/loads the checkpoint (244 tensors); `bind` checks the
//! target geometry and materializes the vocabulary tables; the round runner
//! (`round.zig`) builds `graph.Inputs` from the per-request tap context
//! (`Dspine2TapCtx`) and calls `graph.draft`.

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const log = @import("../../../../sdk/util/log.zig");
const mlx_gguf = @import("../../../../sdk/quant/gguf/root.zig");
const transformer_mod = @import("../../transformer.zig");
const hadamard = @import("../../methods/hadamard.zig");
const dspine2_config = @import("config.zig");
const dspine2_weights = @import("weights.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Transformer = transformer_mod.Transformer;
const Trunk = @import("../../../../plugins/qwen4_exp/trunk.zig").Trunk;

/// The draft graph's fixed residual width (`graph.zig`).
pub const DRAFT_HIDDEN: u32 = 2048;
/// The shipped checkpoint reads target QSA layer 39; the trunk must be at
/// least that deep and the final-normed hidden capture (`n_cap - 1`) must not
/// collide with an aux capture id.
pub const MIN_TARGET_LAYERS: u32 = 40;

/// Capture ids for the trunk forward: the five aux target layers, the
/// final-normed hidden (`lm_head` input) layer `n_cap - 1`, and a spare 0
/// sentinel (never part of `capture_len`). Pure host so the id plan is
/// testable without a trunk. Returns the live length (6).
pub fn planCaptureIds(cfg: *const dspine2_config.Config, n_cap: u32, out: *[7]u32) !usize {
    try cfg.validateAgainstTrunk(n_cap);
    if (n_cap < MIN_TARGET_LAYERS) return error.Dspine2TargetMismatch;
    const final_id = n_cap - 1;
    for (cfg.target_layer_ids) |id| {
        if (id == final_id) return error.Dspine2CaptureIdConflict;
    }
    const n = cfg.target_layer_ids.len;
    @memcpy(out[0..n], &cfg.target_layer_ids);
    out[n] = final_id;
    out[n + 1] = 0;
    return n + 1;
}

pub const Dspine2Model = struct {
    allocator: std.mem.Allocator,
    pack: dspine2_weights.Pack,
    cfg: dspine2_config.Config,
    s: S,
    /// Number of trunk layers (`layerCap(n)`); the last capture id is `n_cap - 1`.
    n_cap: u32 = 0,
    /// Capture ids handed to the trunk forward: the five aux layers then the
    /// final normed hidden (`lm_head` input) layer.
    capture_ids: [7]u32 = .{ 19, 23, 27, 31, 35, 39, 0 },
    capture_len: usize = 6,
    qsa_layers: [5]u32 = .{ 23, 27, 31, 35, 39 },
    gdn_layers: [2]u32 = .{ 34, 38 },
    block_size: u32 = 8,
    /// Dense bf16 target tables, owned by the model (see `bind`).
    emb: A = .{ .ctx = null },
    lm_head: A = .{ .ctx = null },

    pub fn loadDspine2(io: std.Io, allocator: std.mem.Allocator, s: S, model_dir: []const u8) !Dspine2Model {
        var pack = try dspine2_weights.load(io, allocator, s, model_dir);
        errdefer pack.deinit();
        return .{
            .allocator = allocator,
            .pack = pack,
            .cfg = pack.cfg,
            .s = s,
            .block_size = pack.cfg.block_size,
        };
    }

    pub fn deinit(self: *Dspine2Model) void {
        if (self.emb.ctx != null) _ = mlx.mlx_array_free(self.emb);
        if (self.lm_head.ctx != null) _ = mlx.mlx_array_free(self.lm_head);
        self.emb = .{ .ctx = null };
        self.lm_head = .{ .ctx = null };
        self.pack.deinit();
    }

    /// Capture ids for the trunk forward (`[19,23,27,31,35, n_cap-1]`).
    pub fn captureIds(self: *const Dspine2Model) []const u32 {
        return self.capture_ids[0..self.capture_len];
    }

    /// Validate the target geometry / layer kinds and materialize the dense
    /// vocabulary tables. `target` is the served shell (its `qwen4Trunk()`
    /// must be `trunk`); the trunk exposes the adopted `emb_*` / `lm_head_*`.
    pub fn bind(self: *Dspine2Model, target: *Transformer, trunk: *Trunk) !void {
        const cfg = &self.cfg;
        const trunk_cfg = &trunk.config;

        const inner = target.qwen4Trunk() orelse {
            log.err("[dspine2] target is not a qwen4_exp model (no trunk)\n", .{});
            return error.Dspine2NeedsQwen4Trunk;
        };
        if (inner != trunk) {
            log.err("[dspine2] trunk does not belong to the target shell\n", .{});
            return error.Dspine2TargetMismatch;
        }
        if (!target.supportsLayerCapture()) {
            log.err("[dspine2] target arch '{s}' does not run a capture-capable forward path\n", .{target.config.model_type});
            return error.Dspine2TargetMismatch;
        }

        cfg.validateAgainstTrunk(trunk_cfg.num_hidden_layers) catch |err| {
            log.err("[dspine2] target layer ids {any}/{any} out of range for {d}-layer target\n", .{
                cfg.target_layer_ids, cfg.qsa_target_layers, trunk_cfg.num_hidden_layers,
            });
            return err;
        };
        const n_cap = trunk_cfg.num_hidden_layers;
        if (n_cap < MIN_TARGET_LAYERS) {
            log.err("[dspine2] target has {d} layers; need at least {d} (QSA layer 39 + final hidden)\n", .{ n_cap, MIN_TARGET_LAYERS });
            return error.Dspine2TargetMismatch;
        }
        if (cfg.hidden_size != DRAFT_HIDDEN or trunk_cfg.hidden_size != DRAFT_HIDDEN or target.config.hidden_size != DRAFT_HIDDEN) {
            log.err("[dspine2] hidden_size mismatch: draft={d} target={d}, need {d}\n", .{
                cfg.hidden_size, trunk_cfg.hidden_size, DRAFT_HIDDEN,
            });
            return error.Dspine2TargetMismatch;
        }
        if (trunk_cfg.vocab_size != cfg.vocab_size or target.config.vocab_size != cfg.vocab_size) {
            log.err("[dspine2] vocab_size mismatch: draft={d} target={d}\n", .{
                cfg.vocab_size, trunk_cfg.vocab_size,
            });
            return error.Dspine2TargetMismatch;
        }
        // QSA reads full attention (the draft taps all KV rows); a sliding
        // target would silently truncate them.
        if (trunk_cfg.has_sliding_window) {
            log.err("[dspine2] target slides its attention (window {d}); QSA layers must be full attention\n", .{trunk_cfg.sliding_window});
            return error.Dspine2TargetMismatch;
        }
        if (trunk.moe_layers.len < n_cap) {
            log.err("[dspine2] target exposes {d} attention layers, expected {d}\n", .{ trunk.moe_layers.len, n_cap });
            return error.Dspine2TargetMismatch;
        }
        for (cfg.qsa_target_layers) |id| {
            const lw = &trunk.moe_layers[id];
            if (lw.is_linear or lw.attn != .full or lw.attn.full.idx_qk_w.ctx == null) {
                log.err("[dspine2] target layer {d} is not a QSA full-attention layer\n", .{id});
                return error.Dspine2TargetMismatch;
            }
        }
        if (cfg.enable_clsm_gdn) {
            for (cfg.gdn_layer_map, cfg.gdn_modes) |maybe_id, mode| {
                if (mode == .none) continue;
                const id = maybe_id orelse continue;
                const lw = &trunk.moe_layers[id];
                if (!lw.is_linear or lw.attn != .linear) {
                    log.err("[dspine2] target layer {d} is not a GDN linear-attention layer\n", .{id});
                    return error.Dspine2TargetMismatch;
                }
            }
        }

        var ids: [7]u32 = undefined;
        const capture_len = planCaptureIds(cfg, n_cap, &ids) catch |err| {
            log.err("[dspine2] cannot plan capture ids for {d}-layer target: {s}\n", .{ n_cap, @errorName(err) });
            return err;
        };
        self.n_cap = n_cap;
        self.capture_ids = ids;
        self.capture_len = capture_len;
        self.qsa_layers = cfg.qsa_target_layers;
        self.gdn_layers = cfg.requiredGdnLayers();

        // A `--lora` adapter on the output projection is served unfused; the
        // draft reads the raw head table, so it would diverge from the target.
        if (trunk.lm_head_lora.at.ctx != null) {
            log.err("[dspine2] target serves an lm_head LoRA adapter; the draft cannot share the adapted head\n", .{});
            return error.Dspine2HeadAdapterUnsupported;
        }

        if (self.emb.ctx == null) {
            const tables = try materializeTables(target, cfg);
            self.emb = tables.emb;
            self.lm_head = tables.lm_head;
        }

        // Cached core rows of the target tables the QSP bridge reads.
        var emb_core = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb_core);
        try mlx.check(mlx.mlx_take_axis(&emb_core, self.emb, self.pack.core_ids, 0, self.s));
        var lm_core = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lm_core);
        try mlx.check(mlx.mlx_take_axis(&lm_core, self.lm_head, self.pack.core_ids, 0, self.s));
        try dspine2_weights.setCoreTables(&self.pack, emb_core, lm_core);

        // Turn on the qwen4_exp HC capture sites the draft reads its taps from.
        target.config.dflash_bound = true;
        log.info("[dspine2] bound to {d}-layer target: capture ids {any}, qsa {any}, gdn {any}, tables [{d},{d}] bf16\n", .{
            n_cap, self.captureIds(), self.qsa_layers, self.gdn_layers, cfg.vocab_size, cfg.hidden_size,
        });
    }

    /// Approximate resident bytes of the sidecar (draft weights + tables).
    pub fn residentBytes(self: *const Dspine2Model) u64 {
        var bytes: u64 = 0;
        for (self.pack.arena.items) |x| {
            const n: u64 = blk: {
                const shape = mlx.getShape(x);
                var prod: u64 = 1;
                for (shape) |d| prod *= @intCast(@max(d, 0));
                break :blk prod;
            };
            bytes += n * 2; // bf16-dominated; f32 tables are a small fraction
        }
        for ([_]A{ self.emb, self.lm_head }) |t| {
            if (t.ctx == null) continue;
            const n: u64 = blk: {
                const shape = mlx.getShape(t);
                var prod: u64 = 1;
                for (shape) |d| prod *= @intCast(@max(d, 0));
                break :blk prod;
            };
            bytes += n * 2;
        }
        return bytes;
    }
};

const VocabTable = enum { emb, lm_head };

const Tables = struct {
    emb: A,
    lm_head: A,
};

fn materializeTables(target: *Transformer, cfg: *const dspine2_config.Config) !Tables {
    const emb = try materializeVocabTable(target, .emb, cfg);
    errdefer _ = mlx.mlx_array_free(emb);
    const lm_head = try materializeVocabTable(target, .lm_head, cfg);
    errdefer _ = mlx.mlx_array_free(lm_head);
    return .{ .emb = emb, .lm_head = lm_head };
}

/// Materialize one target vocabulary table as dense bf16 `[V,H]`, owned by
/// the caller: dense -> cast; GGUF blocks -> `mlx_gguf.kernels.dequantize`;
/// quantized (affine / nvfp4 / mxfp4 / mxfp8) -> one full-table
/// `mlx_dequantize`; then undo a Hadamard pack rotation through the target's
/// `rht` registry. An `emb_scale` (e.g. Gemma's sqrt(hidden) post-scale that
/// `embedding()` applies after gathering) is folded into the `emb` table once,
/// since the draft graph reads the table rows directly.
fn materializeVocabTable(target: *Transformer, which: VocabTable, cfg: *const dspine2_config.Config) !A {
    const w = if (which == .emb) target.emb_w else target.lm_head_w;
    const sc = if (which == .emb) target.emb_s else target.lm_head_s;
    const bi = if (which == .emb) target.emb_b else target.lm_head_b;
    if (w.ctx == null) {
        log.err("[dspine2] target has no {s} table\n", .{@tagName(which)});
        return error.MissingWeight;
    }

    // Owned dense bf16 [V,H] table, before unrotation.
    const raw: A = blk: {
        var full = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(full);
        if (sc.ctx == null) {
            switch (mlx.mlx_array_dtype(w)) {
                .bfloat16, .float16, .float32 => {},
                else => {
                    log.err("[dspine2] dense {s} table has unsupported dtype {s}\n", .{ @tagName(which), @tagName(mlx.mlx_array_dtype(w)) });
                    return error.Dspine2VocabTableUnsupported;
                },
            }
            try mlx.check(mlx.mlx_astype(&full, w, .bfloat16, target.s));
        } else if (mlx_gguf.kernels.infoOf(w, sc)) |info| {
            full = try mlx_gguf.kernels.dequantize(info.ty, w, .bfloat16, target.s);
        } else {
            const qp = target.quantParamsHinted(w, sc, cfg.hidden_size);
            if (qp.mode == .gguf) {
                log.err("[dspine2] {s} table declares GGUF quantized blocks that are not a GGUF block layout\n", .{@tagName(which)});
                return error.Dspine2VocabTableUnsupported;
            }
            try mlx.check(mlx.mlx_dequantize(
                &full,
                w,
                sc,
                bi,
                mlx.mlx_optional_int.some(@intCast(qp.group_size)),
                mlx.mlx_optional_int.some(@intCast(qp.bits)),
                qp.mode.cstr(),
                .{}, // global_scale (null)
                .{ .value = .bfloat16, .has_value = true },
                target.s,
            ));
        }
        break :blk full;
    };

    // The de-rotator takes ownership of `raw` (frees it on error).
    var out = switch (which) {
        .emb => try target.unrotateEmbedding(raw),
        .lm_head => try hadamard.unrotateHeadTable(target, raw),
    };
    errdefer _ = mlx.mlx_array_free(out);

    if (which == .emb) if (target.emb_scale) |scale| {
        var scaled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, out, scale, target.s));
        var bf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bf);
        try mlx.check(mlx.mlx_astype(&bf, scaled, .bfloat16, target.s));
        _ = mlx.mlx_array_free(scaled);
        _ = mlx.mlx_array_free(out);
        out = bf;
    };

    try checkTableShape(which, out, cfg);
    return out;
}

fn checkTableShape(which: VocabTable, table: A, cfg: *const dspine2_config.Config) !void {
    const sh = mlx.getShape(table);
    if (sh.len != 2 or sh[0] != @as(c_int, @intCast(cfg.vocab_size)) or sh[1] != @as(c_int, @intCast(cfg.hidden_size))) {
        log.err("[dspine2] target {s} table has shape {any}, expected [{d},{d}]\n", .{
            @tagName(which), sh, cfg.vocab_size, cfg.hidden_size,
        });
        return error.Dspine2TargetMismatch;
    }
    if (mlx.mlx_array_dtype(table) != .bfloat16) return error.Dspine2VocabTableUnsupported;
}

// ── tests ──

const model_mod = @import("../../../../sdk/config/model.zig");

fn blankTransformer(s: S, cfg: model_mod.ModelConfig) Transformer {
    var x: Transformer = undefined;
    x.config = cfg;
    x.s = s;
    x.allocator = std.testing.allocator;
    x.emb_w = .{ .ctx = null };
    x.emb_s = .{ .ctx = null };
    x.emb_b = .{ .ctx = null };
    x.emb_scale = null;
    x.lm_head_w = .{ .ctx = null };
    x.lm_head_s = .{ .ctx = null };
    x.lm_head_b = .{ .ctx = null };
    x.rht = null;
    x.bits_cache = .{};
    return x;
}

fn readF32(s: S, x: A, buf: []f32) !void {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, x, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const n = mlx.mlx_array_size(c);
    if (n > buf.len) return error.TestBufferTooSmall;
    const data = mlx.mlx_array_data_float32(c) orelse return error.MissingData;
    @memcpy(buf[0..n], data[0..n]);
}

test "dspine2 model: planCaptureIds builds [aux..., n_cap-1, 0] and rejects bad geometry" {
    const cfg = dspine2_config.Config{};
    var ids: [7]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 6), try planCaptureIds(&cfg, 40, &ids));
    try std.testing.expectEqualSlices(u32, &[_]u32{ 19, 23, 27, 31, 35, 39, 0 }, &ids);
    try std.testing.expectEqual(@as(usize, 6), try planCaptureIds(&cfg, 61, &ids));
    try std.testing.expectEqualSlices(u32, &[_]u32{ 19, 23, 27, 31, 35, 60, 0 }, &ids);
    try std.testing.expectError(error.Dspine2TargetLayerOutOfRange, planCaptureIds(&cfg, 39, &ids));
    try std.testing.expectError(error.Dspine2TargetLayerOutOfRange, planCaptureIds(&cfg, 0, &ids));

    // `n_cap - 1` colliding with an aux target layer is refused.
    var collide = dspine2_config.Config{};
    collide.target_layer_ids = .{ 19, 23, 27, 31, 40 };
    try std.testing.expectError(error.Dspine2CaptureIdConflict, planCaptureIds(&collide, 41, &ids));
}

test "dspine2 model: materializeVocabTable casts dense tables to bf16 and folds emb_scale" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const V: u32 = 4;
    const H: u32 = 8;
    var vals: [V * H]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(i % 11);

    const shape = [_]c_int{ @intCast(V), @intCast(H) };
    const raw = mlx.mlx_array_new_data(@ptrCast(&vals), &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(raw);

    var cfg = dspine2_config.Config{};
    cfg.vocab_size = V;
    cfg.hidden_size = H;
    var xfm = blankTransformer(s, .{ .hidden_size = H, .vocab_size = V });
    xfm.emb_w = raw;
    xfm.lm_head_w = raw;

    const emb = try materializeVocabTable(&xfm, .emb, &cfg);
    defer _ = mlx.mlx_array_free(emb);
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(emb));
    var sh = mlx.getShape(emb);
    try std.testing.expectEqual(@as(c_int, @intCast(V)), sh[0]);
    try std.testing.expectEqual(@as(c_int, @intCast(H)), sh[1]);
    var got: [V * H]f32 = undefined;
    try readF32(s, emb, &got);
    for (vals, got) |want, have| try std.testing.expect(@abs(want - have) < 0.05);

    // head: same dense cast without the embedding scale
    const head = try materializeVocabTable(&xfm, .lm_head, &cfg);
    defer _ = mlx.mlx_array_free(head);
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(head));
    sh = mlx.getShape(head);

    const scale = mlx.mlx_array_new_float(2.5);
    defer _ = mlx.mlx_array_free(scale);
    xfm.emb_scale = scale;
    const scaled = try materializeVocabTable(&xfm, .emb, &cfg);
    defer _ = mlx.mlx_array_free(scaled);
    try readF32(s, scaled, &got);
    for (vals, got) |want, have| try std.testing.expect(@abs(want * 2.5 - have) < 0.1);
}

test "dspine2 model: materializeVocabTable matches dequantTake on an affine table" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const V: u32 = 32;
    const H: u32 = 128;
    var vals: [V * H]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 97)) - 48)) * 0.03;

    const shape = [_]c_int{ @intCast(V), @intCast(H) };
    const raw_f32 = mlx.mlx_array_new_data(@ptrCast(&vals), &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(raw_f32);
    var raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw);
    try mlx.check(mlx.mlx_astype(&raw, raw_f32, .bfloat16, s));

    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, raw, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var qw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qw);
    var qs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qs);
    var qb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qb);
    try mlx.check(mlx.mlx_vector_array_get(&qw, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&qs, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&qb, triple, 2));

    var cfg = dspine2_config.Config{};
    cfg.vocab_size = V;
    cfg.hidden_size = H;
    var xfm = blankTransformer(s, .{ .hidden_size = H, .vocab_size = V, .quant_bits = 4, .quant_group_size = 64 });
    xfm.emb_w = qw;
    xfm.emb_s = qs;
    xfm.emb_b = qb;

    const full = try materializeVocabTable(&xfm, .emb, &cfg);
    defer _ = mlx.mlx_array_free(full);
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(full));
    const sh = mlx.getShape(full);
    try std.testing.expectEqual(@as(c_int, @intCast(V)), sh[0]);
    try std.testing.expectEqual(@as(c_int, @intCast(H)), sh[1]);

    const ids_vals = [_]i32{ 0, 7, 31 };
    const ids_shape = [_]c_int{3};
    const ids = mlx.mlx_array_new_data(@ptrCast(&ids_vals), &ids_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(ids);
    const ref = try xfm.dequantTake(qw, qs, qb, ids);
    defer _ = mlx.mlx_array_free(ref);
    const taken = blk: {
        var t = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(t);
        try mlx.check(mlx.mlx_take_axis(&t, full, ids, 0, s));
        break :blk t;
    };
    defer _ = mlx.mlx_array_free(taken);

    var ref_f: [3 * H]f32 = undefined;
    var got_f: [3 * H]f32 = undefined;
    try readF32(s, ref, &ref_f);
    try readF32(s, taken, &got_f);
    for (ref_f, got_f) |a, b| try std.testing.expect(@abs(a - b) < 1e-3);
}

test "dspine2 model: loads the shipped checkpoint when it is on disk" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var dir_buf: [512]u8 = undefined;
    const dir = blk: {
        if (std.c.getenv("DSPINE2_CHECKPOINT")) |d| break :blk std.mem.span(d);
        const home = std.c.getenv("HOME") orelse return error.SkipZigTest;
        break :blk std.fmt.bufPrint(&dir_buf, "{s}/.cache/huggingface/hub/models--tencent--Qwen4-35B-A3B-DSpine2-b8/snapshots/52c91fbb36fb9e9e6de6300869b931fd9b18c97e", .{std.mem.span(home)}) catch return error.SkipZigTest;
    };
    var cfg_buf: [512]u8 = undefined;
    {
        const cfg_path = std.fmt.bufPrint(&cfg_buf, "{s}/config.json", .{dir}) catch return error.SkipZigTest;
        const f = std.Io.Dir.openFileAbsolute(std.testing.io, cfg_path, .{}) catch return error.SkipZigTest;
        f.close(std.testing.io);
    }
    const s = mlx.gpuStream();
    var m = try Dspine2Model.loadDspine2(std.testing.io, allocator, s, dir);
    defer m.deinit();
    try std.testing.expectEqual(@as(u32, 8), m.block_size);
    try std.testing.expectEqual(@as(usize, 6), m.capture_len);
    try std.testing.expectEqualSlices(u32, &m.cfg.target_layer_ids, m.captureIds()[0..5]);
    try std.testing.expectEqual(@as(usize, 6), m.captureIds().len);
    try std.testing.expect(m.emb.ctx == null and m.lm_head.ctx == null);
    try std.testing.expect(m.pack.emb_core == null and m.pack.lm_core == null);
}
