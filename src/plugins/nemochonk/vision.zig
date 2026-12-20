//! Pixtral Vision tower + 2x2 channel-major Patch Merger + Vision-Language Adapter for NemoChonk (`mistral_large5`),
//! implementing `abi.MediaHooks` (`prepare`, `tower`, `placeholder_rows`):
//! - Aspect-preserving resize capped at `max_image_size` (1540), rounded up to `patch_size * spatial_merge_size` (28)
//! - Exact Pillow bicubic resample + CLIP RGB mean/std normalization -> NHWC `[1, H_out, W_out, 3]`
//! - `patch_conv` (`Conv2d`, 14x14, stride 14, OIHW->OHWI at load) -> `ln_pre` (`RMSNorm`)
//! - 2D interleaved RoPE (`precompute_freqs_cis_2d`) + bidirectional SwiGLU ViT blocks
//! - `pre_mm_projector_norm` -> channel-major 2x2 `patch_merger` (`[nrows, ncols, D, m, m]`) -> `vision_language_adapter` (`GELU(tanh)`).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");
const config = @import("config.zig");
const weights = @import("weights.zig");

const gpa = std.heap.c_allocator;
const Array = mlx.mlx_array;
const Verdict = abi.Verdict;
const Linear = weights.Linear;

pub const GridPlan = struct {
    nrows: u32,
    ncols: u32,
    h_p: u32,
    w_p: u32,
    h_out: u32,
    w_out: u32,
};

/// Compute Pixtral target pixel size and patch grid matching `mistral_common` `ImageEncoder`.
pub fn computeGrid(in_h: u32, in_w: u32, v: config.VisionConfig, budget: u64) GridPlan {
    const stride = v.patch_size * v.spatial_merge_size;
    const max_edge = v.max_image_size;
    const fh: f64 = @floatFromInt(in_h);
    const fw: f64 = @floatFromInt(in_w);
    const fmax: f64 = @floatFromInt(max_edge);
    const ratio = @max(fh / fmax, fw / fmax);
    const h_s: u32 = if (ratio > 1.0) @max(1, @as(u32, @intFromFloat(@floor(fh / ratio)))) else in_h;
    const w_s: u32 = if (ratio > 1.0) @max(1, @as(u32, @intFromFloat(@floor(fw / ratio)))) else in_w;

    const max_cells = max_edge / stride;
    var nrows: u32 = @min(max_cells, (h_s - 1) / stride + 1);
    var ncols: u32 = @min(max_cells, (w_s - 1) / stride + 1);

    if (budget > 0) {
        const cur_px: u64 = @as(u64, nrows * stride) * @as(u64, ncols * stride);
        if (cur_px > budget) {
            const scale = @sqrt(@as(f64, @floatFromInt(budget)) / @as(f64, @floatFromInt(cur_px)));
            nrows = @max(1, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(nrows)) * scale))));
            ncols = @max(1, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(ncols)) * scale))));
        }
    }

    return .{
        .nrows = nrows,
        .ncols = ncols,
        .h_p = nrows * v.spatial_merge_size,
        .w_p = ncols * v.spatial_merge_size,
        .h_out = nrows * stride,
        .w_out = ncols * stride,
    };
}

/// Resize an RGB8 image with Pillow bicubic and CLIP-normalize into an owned NHWC f32 buffer `[H_out * W_out * 3]`.
pub fn preprocessRgbNhwc(
    allocator: std.mem.Allocator,
    rgb: []const u8,
    in_h: u32,
    in_w: u32,
    plan: GridPlan,
    v: config.VisionConfig,
) ![]f32 {
    var resized_owned: ?[]u8 = null;
    defer if (resized_owned) |buf| allocator.free(buf);

    const src: []const u8 = if (plan.h_out != in_h or plan.w_out != in_w) blk: {
        const buf = try qwen_vision.resizeInterleavedPil(allocator, rgb, in_h, in_w, plan.h_out, plan.w_out, 3, .bicubic);
        resized_owned = buf;
        break :blk buf;
    } else rgb;

    const n_px: usize = @as(usize, plan.h_out) * @as(usize, plan.w_out);
    const out = try allocator.alloc(f32, n_px * 3);
    const inv_255: f32 = 1.0 / 255.0;
    const mean = v.image_mean;
    const inv_std = [3]f32{ 1.0 / v.image_std[0], 1.0 / v.image_std[1], 1.0 / v.image_std[2] };
    for (0..n_px) |i| {
        const base = i * 3;
        out[base + 0] = (@as(f32, @floatFromInt(src[base + 0])) * inv_255 - mean[0]) * inv_std[0];
        out[base + 1] = (@as(f32, @floatFromInt(src[base + 1])) * inv_255 - mean[1]) * inv_std[1];
        out[base + 2] = (@as(f32, @floatFromInt(src[base + 2])) * inv_255 - mean[2]) * inv_std[2];
    }
    return out;
}

/// `MediaHooks.prepare`: resize + CLIP-normalize one RGB8 image into NHWC `[1, H_out, W_out, 3]` f32.
pub fn prepare(p: *const abi.Parsed, in: *const abi.MediaInput, budget: u64, out: *abi.MediaItem) callconv(.c) Verdict {
    if (in.kind != .image) return Verdict.refuse(.unsupported, "nemochonk: only image inputs are supported");
    const v = config.of(p).vision orelse return Verdict.refuse(.unsupported, "nemochonk: this pack has no vision tower");
    if (in.width == 0 or in.height == 0 or in.rgb.len != @as(usize, in.width) * @as(usize, in.height) * 3)
        return Verdict.refuse(.failed, "nemochonk: invalid RGB8 image buffer");

    const plan = computeGrid(in.height, in.width, v, budget);
    const nhwc = preprocessRgbNhwc(gpa, in.rgb.slice(), in.height, in.width, plan, v) catch
        return Verdict.refuse(.failed, "nemochonk: image preprocessing failed");
    defer gpa.free(nhwc);

    const shape = [_]c_int{ 1, @intCast(plan.h_out), @intCast(plan.w_out), 3 };
    const arr = mlx.mlx_array_new_data(nhwc.ptr, &shape, 4, .float32);
    if (arr.ctx == null) return Verdict.refuse(.failed, "nemochonk: failed to allocate pixel array");

    out.* = .{
        .kind = .image,
        .rows = plan.nrows * plan.ncols,
        .grid = .{ 1, plan.h_p, plan.w_p },
        .pixels = .{ .ctx = arr.ctx },
    };
    return .ok;
}

/// `MediaHooks.placeholder_rows`: emit `nrows` rows of `ncols * [IMG]` terminated by `[IMG_BREAK]` (`r < nrows-1`)
/// or `[IMG_END]` (`r == nrows-1`), totaling `nrows * (ncols + 1)` tokens.
pub fn placeholderRows(p: *const abi.Parsed, item: *const abi.MediaItem, _: *const abi.TextTokens, out: [*]u32, cap: u32) callconv(.c) u32 {
    if (item.kind != .image) return 0;
    const v = config.of(p).vision orelse return 0;
    if (item.grid[1] == 0 or item.grid[2] == 0 or
        item.grid[1] % v.spatial_merge_size != 0 or item.grid[2] % v.spatial_merge_size != 0)
        return 0;

    const nrows = item.grid[1] / v.spatial_merge_size;
    const ncols = item.grid[2] / v.spatial_merge_size;
    const total = nrows * (ncols + 1);
    if (total > cap) return 0;

    var pos: u32 = 0;
    for (0..nrows) |r| {
        @memset(out[pos .. pos + ncols], v.image_token_id);
        pos += ncols;
        out[pos] = if (r + 1 < nrows) v.image_break_token_id else v.image_end_token_id;
        pos += 1;
    }
    return pos;
}

pub const VitLayer = struct {
    attn_norm: Array = .{},
    wq: Linear = .{},
    wk: Linear = .{},
    wv: Linear = .{},
    wo: Linear = .{},
    ffn_norm: Array = .{},
    w1: Linear = .{},
    w2: Linear = .{},
    w3: Linear = .{},

    pub fn deinit(self: *VitLayer) void {
        if (self.attn_norm.ctx != null) _ = mlx.mlx_array_free(self.attn_norm);
        if (self.ffn_norm.ctx != null) _ = mlx.mlx_array_free(self.ffn_norm);
        self.wq.deinit();
        self.wk.deinit();
        self.wv.deinit();
        self.wo.deinit();
        self.w1.deinit();
        self.w2.deinit();
        self.w3.deinit();
        self.* = .{};
    }
};

/// Optional intermediate capture for parity tests.
pub const DebugTrace = struct {
    vit_out: Array = .{},
    merged_out: Array = .{},

    pub fn deinit(self: *DebugTrace) void {
        if (self.vit_out.ctx != null) _ = mlx.mlx_array_free(self.vit_out);
        if (self.merged_out.ctx != null) _ = mlx.mlx_array_free(self.merged_out);
        self.* = .{};
    }
};

pub const VisionTower = struct {
    vcfg: config.VisionConfig,
    text_hidden: u32,
    text_rms_norm_eps: f32,
    s: mlx.mlx_stream,
    /// Patch conv weight transposed at load from safetensors OIHW `[D_v, 3, P, P]` -> MLX OHWI `[D_v, P, P, 3]`.
    patch_conv_ohwi: Array = .{},
    ln_pre: Array = .{},
    layers: []VitLayer = &.{},
    pre_proj_norm: Array = .{},
    merger: Linear = .{},
    adapter_in: Linear = .{},
    adapter_in_bias: Array = .{},
    adapter_out: Linear = .{},
    adapter_out_bias: Array = .{},

    pub fn deinit(self: *VisionTower) void {
        inline for (.{ self.patch_conv_ohwi, self.ln_pre, self.pre_proj_norm, self.adapter_in_bias, self.adapter_out_bias }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.layers) |*l| l.deinit();
        if (self.layers.len > 0) gpa.free(self.layers);
        self.merger.deinit();
        self.adapter_in.deinit();
        self.adapter_out.deinit();
        self.layers = &.{};
    }

    /// Load Pixtral vision weights when `cfg.vision` is configured and vision tensors exist in `ctx.weights`.
    /// Returns `null` cleanly for text-only packs or `--no-vision` loads.
    pub fn load(ctx: *const abi.LoadCtx, cfg: *const config.Config) !?VisionTower {
        const vcfg = cfg.vision orelse return null;
        const src = ctx.weights orelse return error.NoWeightSource;
        const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
        const r = weights.Reader.init(src, cfg, s);

        const enc_prefixes = [_][]const u8{ "vision_encoder", "mm_embeddings.vision_encoder", "vision_tower" };
        var kb: [320]u8 = undefined;
        const pc_key = r.findKey(&kb, &enc_prefixes, "patch_conv.weight") catch return null;

        var vt: VisionTower = .{
            .vcfg = vcfg,
            .text_hidden = cfg.hidden_size,
            .text_rms_norm_eps = cfg.rms_norm_eps,
            .s = s,
        };
        errdefer vt.deinit();

        // Transpose patch_conv from OIHW `[D_v, 3, P, P]` to OHWI `[D_v, P, P, 3]` for MLX conv2d.
        const pc_raw = r.raw(pc_key);
        const pc_sh = mlx.getShape(pc_raw);
        if (pc_sh.len != 4) return error.BadPatchConvShape;
        vt.patch_conv_ohwi = blk: {
            var pc_ohwi = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(pc_ohwi);
            if (pc_sh[3] == 3 and pc_sh[1] == @as(c_int, @intCast(vcfg.patch_size))) {
                try mlx.check(mlx.mlx_array_set(&pc_ohwi, pc_raw));
            } else {
                try mlx.check(mlx.mlx_transpose_axes(&pc_ohwi, pc_raw, &[_]c_int{ 0, 2, 3, 1 }, 4, s));
                try mlx.check(mlx.mlx_array_eval(pc_ohwi));
            }
            break :blk pc_ohwi;
        };

        vt.ln_pre = try r.share(try r.findKey(&kb, &enc_prefixes, "ln_pre.weight"));

        vt.layers = try gpa.alloc(VitLayer, vcfg.num_hidden_layers);
        for (vt.layers) |*l| l.* = .{};

        var p0_buf: [96]u8 = undefined;
        var p1_buf: [96]u8 = undefined;
        var p2_buf: [96]u8 = undefined;
        const dv = vcfg.hidden_size;
        const inter = vcfg.intermediate_size;
        for (vt.layers, 0..) |*L, li| {
            const p0 = try std.fmt.bufPrint(&p0_buf, "vision_encoder.transformer.layers.{d}", .{li});
            const p1 = try std.fmt.bufPrint(&p1_buf, "mm_embeddings.vision_encoder.transformer.layers.{d}", .{li});
            const p2 = try std.fmt.bufPrint(&p2_buf, "vision_tower.transformer.layers.{d}", .{li});
            const lp = [_][]const u8{ p0, p1, p2 };

            L.attn_norm = try r.share(try r.findKey(&kb, &lp, "attention_norm.weight"));
            L.wq = r.loadLinearAny(&lp, "attention.wq", dv) catch try r.loadLinearAny(&lp, "attention.q_proj", dv);
            L.wk = r.loadLinearAny(&lp, "attention.wk", dv) catch try r.loadLinearAny(&lp, "attention.k_proj", dv);
            L.wv = r.loadLinearAny(&lp, "attention.wv", dv) catch try r.loadLinearAny(&lp, "attention.v_proj", dv);
            L.wo = r.loadLinearAny(&lp, "attention.wo", dv) catch try r.loadLinearAny(&lp, "attention.o_proj", dv);

            L.ffn_norm = try r.share(try r.findKey(&kb, &lp, "ffn_norm.weight"));
            L.w1 = r.loadLinearAny(&lp, "feed_forward.w1", dv) catch try r.loadLinearAny(&lp, "feed_forward.gate_proj", dv);
            L.w2 = r.loadLinearAny(&lp, "feed_forward.w2", inter) catch try r.loadLinearAny(&lp, "feed_forward.down_proj", inter);
            L.w3 = r.loadLinearAny(&lp, "feed_forward.w3", dv) catch try r.loadLinearAny(&lp, "feed_forward.up_proj", dv);
        }

        if (vcfg.add_pre_mm_projector_layer_norm) {
            const norm_cands = [_][]const u8{
                "pre_mm_projector_norm.weight",
                "mm_embeddings.pre_mm_projector_norm.weight",
                "multi_modal_projector.norm.weight",
            };
            const nk = blk: {
                for (norm_cands) |cand| if (r.has(cand)) break :blk cand;
                return error.MissingWeight;
            };
            vt.pre_proj_norm = try r.share(nk);
        }

        const merge_in = dv * vcfg.spatial_merge_size * vcfg.spatial_merge_size;
        const merger_bases = [_][]const u8{
            "patch_merger.merging_layer",
            "mm_embeddings.patch_merger.merging_layer",
            "multi_modal_projector.patch_merger.merging_layer",
        };
        const m_base = blk: {
            for (merger_bases) |cand| {
                const wk = try std.fmt.bufPrint(&kb, "{s}.weight", .{cand});
                if (r.has(wk)) break :blk cand;
            }
            return error.MissingWeight;
        };
        vt.merger = try r.loadLinear(m_base, merge_in);

        const win_bases = [_][]const u8{
            "vision_language_adapter.w_in",
            "mm_embeddings.vision_language_projection.0",
            "multi_modal_projector.linear_1",
        };
        const win_base = blk: {
            for (win_bases) |cand| {
                const wk = try std.fmt.bufPrint(&kb, "{s}.weight", .{cand});
                if (r.has(wk)) break :blk cand;
            }
            return error.MissingWeight;
        };
        vt.adapter_in = try r.loadLinear(win_base, dv);
        const win_bk = try std.fmt.bufPrint(&kb, "{s}.bias", .{win_base});
        if (r.has(win_bk)) vt.adapter_in_bias = try r.share(win_bk);

        const wout_bases = [_][]const u8{
            "vision_language_adapter.w_out",
            "mm_embeddings.vision_language_projection.2",
            "multi_modal_projector.linear_2",
        };
        const wout_base = blk: {
            for (wout_bases) |cand| {
                const wk = try std.fmt.bufPrint(&kb, "{s}.weight", .{cand});
                if (r.has(wk)) break :blk cand;
            }
            return error.MissingWeight;
        };
        vt.adapter_out = try r.loadLinear(wout_base, cfg.hidden_size);
        const wout_bk = try std.fmt.bufPrint(&kb, "{s}.bias", .{wout_base});
        if (r.has(wout_bk)) vt.adapter_out_bias = try r.share(wout_bk);

        return vt;
    }

    /// Encode one prepared image (`pixels_nhwc` `[1, H_out, W_out, 3]`, raw patch grid `(h_p, w_p)`) into
    /// `[nrows * ncols, text_hidden]` (owned by caller).
    pub fn forward(self: *const VisionTower, pixels_nhwc: Array, h_p: u32, w_p: u32) !Array {
        return self.forwardWithDebug(pixels_nhwc, h_p, w_p, null);
    }

    pub fn forwardWithDebug(self: *const VisionTower, pixels_nhwc: Array, h_p: u32, w_p: u32, trace: ?*DebugTrace) !Array {
        const v = self.vcfg;
        if (h_p == 0 or w_p == 0 or h_p % v.spatial_merge_size != 0 or w_p % v.spatial_merge_size != 0)
            return error.BadVisionGrid;

        var sc = Scope.init(gpa, self.s);
        defer sc.deinit();

        const p: c_int = @intCast(v.patch_size);
        const dv: c_int = @intCast(v.hidden_size);
        const n_heads: c_int = @intCast(v.num_attention_heads);
        const head_dim: u32 = v.hidden_size / v.num_attention_heads;
        const hd: c_int = @intCast(head_dim);
        const n_patches: c_int = @intCast(h_p * w_p);
        const act_dt = mlx.mlx_array_dtype(self.patch_conv_ohwi);

        // 1. Patch Conv2d (NHWC `[1, H_out, W_out, 3]` * OHWI `[D_v, P, P, 3]`, stride P) -> `[1, N, D_v]` -> `ln_pre`.
        const px_in = if (mlx.mlx_array_dtype(pixels_nhwc) == act_dt) pixels_nhwc else try sc.astype(pixels_nhwc, act_dt);
        var conv_raw = mlx.mlx_array_new();
        const conv_y = try sc.res(mlx.mlx_conv2d(&conv_raw, px_in, self.patch_conv_ohwi, p, p, 0, 0, 1, 1, 1, sc.s), &conv_raw);
        const patches = try sc.reshape(conv_y, &.{ 1, n_patches, dv });
        var x = try sc.rms(patches, self.ln_pre, v.rms_norm_eps);

        // 2. 2D interleaved RoPE tables `[1, 1, N, head_dim / 2]` (FP32).
        const rope = try buildRope2d(&sc, h_p, w_p, head_dim, v.rope_theta);

        // 3. Bidirectional ViT blocks (RMSNorm + 2D-RoPE MHA + SwiGLU).
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        for (self.layers) |*L| {
            const h_in = try sc.rms(x, L.attn_norm, v.rms_norm_eps);
            const q = try applyInterleavedRope2d(&sc, try sc.heads(try L.wq.forward(&sc, h_in), n_heads, hd), rope.cos, rope.sin, n_heads, n_patches, hd);
            const k = try applyInterleavedRope2d(&sc, try sc.heads(try L.wk.forward(&sc, h_in), n_heads, hd), rope.cos, rope.sin, n_heads, n_patches, hd);
            const vv = try sc.heads(try L.wv.forward(&sc, h_in), n_heads, hd);
            const attn = try sc.sdpaMode(q, k, vv, scale, "");
            const attn_out = try L.wo.forward(&sc, try sc.merge(attn));
            x = try sc.add(x, attn_out);

            const f_in = try sc.rms(x, L.ffn_norm, v.rms_norm_eps);
            const g1 = try L.w1.forward(&sc, f_in);
            const g1_f32 = if (mlx.mlx_array_dtype(g1) == .float32) g1 else try sc.astype(g1, .float32);
            const g1_act_f32 = try sc.silu(g1_f32);
            const g1_act = if (mlx.mlx_array_dtype(g1) == .float32) g1_act_f32 else try sc.astype(g1_act_f32, mlx.mlx_array_dtype(g1));
            const up = try L.w3.forward(&sc, f_in);
            const ff = try L.w2.forward(&sc, try sc.mul(g1_act, up));
            x = try sc.add(x, ff);
            // The lazy graph owns its inputs. Extra handles pin every block's buffers at eval.
            sc.releaseExcept(&.{ x, rope.cos, rope.sin });
        }

        if (trace) |tr| {
            try mlx.check(mlx.mlx_array_eval(x));
            tr.vit_out = sc.out(x);
        }

        // 4. Pre-projector RMSNorm (uses text trunk `rms_norm_eps`).
        if (self.pre_proj_norm.ctx != null) {
            x = try sc.rms(x, self.pre_proj_norm, self.text_rms_norm_eps);
        }

        // 5. Channel-major 2x2 Patch Merger matching `F.unfold((1, D, h_p, w_p), m, stride=m)`:
        //    `[1, h_p*w_p, D] -> [nrows, m, ncols, m, D] -> transpose(0,2,4,1,3) -> [1, nrows*ncols, D*m*m]`.
        const m: c_int = @intCast(v.spatial_merge_size);
        const nrows: c_int = @intCast(h_p / v.spatial_merge_size);
        const ncols: c_int = @intCast(w_p / v.spatial_merge_size);
        const x5 = try sc.reshape(x, &.{ nrows, m, ncols, m, dv });
        const x_cm = try sc.transpose(x5, &.{ 0, 2, 4, 1, 3 });
        const unfolded = try sc.reshape(x_cm, &.{ 1, nrows * ncols, dv * m * m });
        const merged = try self.merger.forward(&sc, unfolded);

        if (trace) |tr| {
            try mlx.check(mlx.mlx_array_eval(merged));
            tr.merged_out = sc.out(merged);
        }

        // 6. Vision-Language Adapter: `w_in -> GELU(tanh) -> w_out`.
        var a1 = try self.adapter_in.forward(&sc, merged);
        if (self.adapter_in_bias.ctx != null) a1 = try sc.add(a1, self.adapter_in_bias);
        const a_act = if (v.projector_gelu_tanh_approximate)
            try geluTanh(&sc, a1)
        else
            try sc.geluErf(a1);
        var proj = try self.adapter_out.forward(&sc, a_act);
        if (self.adapter_out_bias.ctx != null) proj = try sc.add(proj, self.adapter_out_bias);

        const out_2d = try sc.reshape(proj, &.{ nrows * ncols, @intCast(self.text_hidden) });
        try mlx.check(mlx.mlx_array_eval(out_2d));
        return sc.out(out_2d);
    }
};

/// `GELU(approximate="tanh")`: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` in FP32, cast back to `x` dtype.
fn geluTanh(sc: *Scope, x: Array) !Array {
    const dt = mlx.mlx_array_dtype(x);
    const xf = if (dt == .float32) x else try sc.astype(x, .float32);
    const x2 = try sc.mul(xf, xf);
    const x3 = try sc.mul(x2, xf);
    const inner = try sc.mulS(try sc.add(xf, try sc.mulS(x3, 0.044715)), @sqrt(2.0 / std.math.pi));
    const y = try sc.mul(try sc.mulS(xf, 0.5), try sc.addS(try sc.tanh(inner), 1.0));
    return if (dt == .float32) y else sc.astype(y, dt);
}

/// Build Pixtral 2D RoPE cos/sin `[1, 1, h_p*w_p, head_dim/2]` (FP32):
/// even frequencies `freqs[::2]` rotate row `r`, odd frequencies `freqs[1::2]` rotate col `c`.
fn buildRope2d(sc: *Scope, h_p: u32, w_p: u32, head_dim: u32, theta: f32) !struct { cos: Array, sin: Array } {
    const half: usize = head_dim / 2;
    const quarter: usize = half / 2;
    const n: usize = @as(usize, h_p) * @as(usize, w_p);

    const inv_freq = try gpa.alloc(f64, half);
    defer gpa.free(inv_freq);
    const ftheta: f64 = theta;
    const fdim: f64 = @floatFromInt(head_dim);
    for (0..half) |k| {
        inv_freq[k] = 1.0 / std.math.pow(f64, ftheta, @as(f64, @floatFromInt(2 * k)) / fdim);
    }

    const cos_buf = try gpa.alloc(f32, n * half);
    defer gpa.free(cos_buf);
    const sin_buf = try gpa.alloc(f32, n * half);
    defer gpa.free(sin_buf);

    for (0..h_p) |r| {
        const fr: f64 = @floatFromInt(r);
        for (0..w_p) |c| {
            const fc: f64 = @floatFromInt(c);
            const base = (r * w_p + c) * half;
            for (0..quarter) |j| {
                const ah = fr * inv_freq[2 * j];
                const aw = fc * inv_freq[2 * j + 1];
                cos_buf[base + j] = @floatCast(@cos(ah));
                sin_buf[base + j] = @floatCast(@sin(ah));
                cos_buf[base + quarter + j] = @floatCast(@cos(aw));
                sin_buf[base + quarter + j] = @floatCast(@sin(aw));
            }
        }
    }

    const shape = [_]c_int{ 1, 1, @intCast(n), @intCast(half) };
    const cos_arr = try sc.fromF32(cos_buf, &shape);
    const sin_arr = try sc.fromF32(sin_buf, &shape);
    return .{ .cos = cos_arr, .sin = sin_arr };
}

/// Apply complex-pair (interleaved) 2D RoPE in FP32 to `x` `[1, H, N, D]`.
fn applyInterleavedRope2d(
    sc: *Scope,
    x: Array,
    cos: Array,
    sin: Array,
    n_heads: c_int,
    n_patches: c_int,
    hd: c_int,
) !Array {
    const dt = mlx.mlx_array_dtype(x);
    const half = @divExact(hd, 2);
    const xf = if (dt == .float32) x else try sc.astype(x, .float32);
    const pairs = try sc.reshape(xf, &.{ 1, n_heads, n_patches, half, 2 });
    const x_even = try sc.reshape(try sc.slice(pairs, 4, 0, 1), &.{ 1, n_heads, n_patches, half });
    const x_odd = try sc.reshape(try sc.slice(pairs, 4, 1, 2), &.{ 1, n_heads, n_patches, half });

    const r_even = try sc.sub(try sc.mul(x_even, cos), try sc.mul(x_odd, sin));
    const r_odd = try sc.add(try sc.mul(x_even, sin), try sc.mul(x_odd, cos));

    const vec = mlx.mlx_vector_array_new_data(&[_]Array{ r_even, r_odd }, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var stacked_raw = mlx.mlx_array_new();
    const stacked = try sc.res(mlx.mlx_stack_axis(&stacked_raw, vec, 4, sc.s), &stacked_raw);
    const out_f32 = try sc.reshape(stacked, &.{ 1, n_heads, n_patches, hd });
    return if (dt == .float32) out_f32 else sc.astype(out_f32, dt);
}

/// `MediaHooks.tower`: encode one prepared `MediaItem` through Pixtral ViT + merger + adapter.
pub fn tower(mp: *anyopaque, item: *const abi.MediaItem, out: *abi.Array) callconv(.c) Verdict {
    if (item.kind != .image) return Verdict.refuse(.unsupported, "nemochonk: only image inputs are supported");
    const m: *@import("plugin.zig").Model = @ptrCast(@alignCast(mp));
    const vt = &(m.vision orelse return Verdict.refuse(.unsupported, "nemochonk: vision tower not loaded"));
    if (item.pixels.ctx == null) return Verdict.refuse(.failed, "nemochonk: missing pixel array");
    const rows = vt.forward(.{ .ctx = item.pixels.ctx }, item.grid[1], item.grid[2]) catch |e| {
        return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    };
    out.* = .{ .ctx = rows.ctx };
    return .ok;
}
