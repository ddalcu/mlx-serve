//! FLiTo voxel decoding stage:
//!   - `SSLatentDecoder`: latent tokens `(1, N, dim_latent)` -> `(1, G, G, G, 8)` coarse volume (`Z, Y, X` order).
//!   - `SparseStructureDecoder`: thin wrapper over shared `src/sdk/mesh/ss_decoder.zig` (`SsDecoder`).
//!   - `extractOccupied`: threshold (`logit >= 0`), permute `(Z, Y, X) -> (X, Y, Z)` -> `(M, 3)` cells & `xyz_w`.
//! Also exports shared `fourierEmbed`, `rmsNorm`, and `geluTanh` helpers used by decoder modules.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const scope_mod = @import("../../mlx/scope.zig");
const resident = @import("../../sdk/weights/resident.zig");
const C = @import("common.zig");
const ss_dec = @import("../../sdk/mesh/ss_decoder.zig");

pub const A = mlx.mlx_array;
pub const Scope = scope_mod.Scope;
pub const Linear = scope_mod.Linear;
pub const Weights = resident.Weights;

pub const LN_EPS: f32 = 1e-6;
pub const FINAL_LN_EPS: f32 = 1e-5;
pub const RMS_EPS: f32 = 1e-8;

pub const asLike = C.asLike;
pub const asDtype = C.asDtype;
pub const rmsNorm = C.rmsNormFp32;
pub const geluTanh = C.tanhGelu;

pub const layerNorm32 = C.layerNorm32;

/// Sinusoidal/cosinusoidal positional encoding delegating to `common.FourierEmbed`.
pub fn fourierEmbed(
    sc: *Scope,
    pos: A,
    include_input: bool,
    min_freq_log2: f32,
    max_freq_log2: f32,
    num_freqs: usize,
) !A {
    const sh = mlx.getShape(pos);
    const dim_pos: u32 = @intCast(sh[sh.len - 1]);
    var fe = try C.FourierEmbed.init(sc.a, dim_pos, include_input, min_freq_log2, max_freq_log2, @intCast(num_freqs), true);
    defer fe.deinit(sc.a);
    return fe.forward(sc, pos);
}

/// Helper to load a Linear layer using a dynamically formatted prefix string.
pub fn loadLinearStr(w: *const Weights, prefix: []const u8, in_dim: u32) !Linear {
    _ = in_dim;
    var buf: [256]u8 = undefined;
    const wk = try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix});
    const weight = w.get(wk) orelse return error.MissingWeight;
    const bk = try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix});
    return .{ .w = weight, .bias = w.get(bk) };
}

pub fn getWStr(w: *const Weights, prefix: []const u8, suffix: []const u8) !A {
    var buf: [256]u8 = undefined;
    const key = if (suffix.len == 0) prefix else try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, suffix });
    return w.get(key) orelse error.MissingWeight;
}

// ── SSLatentDecoder ──────────────────────────────────────────────────────────

pub const SSLatentCfg = struct {
    dim_latent: u32 = 32,
    res_ss_latent: u32 = 16,
    dim_ss_latent: u32 = 8,
    num_blocks: u32 = 4,
    dim_perceiver: u32 = 512,
    dim_qkv: u32 = 512,
    num_self_attn: u32 = 2,
    num_heads: u32 = 8,
    mlp_ratio: u32 = 4,
    add_input_linear: bool = true,
    dim_input_linear: u32 = 512,
};

const TimmMlp = struct {
    fc1: Linear,
    fc2: Linear,

    fn load(w: *const Weights, prefix: []const u8, dim: u32, hidden: u32) !TimmMlp {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        return .{
            .fc1 = try loadLinearStr(w, try std.fmt.bufPrint(&b1, "{s}.fc1", .{prefix}), dim),
            .fc2 = try loadLinearStr(w, try std.fmt.bufPrint(&b2, "{s}.fc2", .{prefix}), hidden),
        };
    }

    fn forward(self: *const TimmMlp, sc: *Scope, x: A) !A {
        return self.fc2.forward(sc, try geluTanh(sc, try self.fc1.forward(sc, x)));
    }
};

const CrossAttn = struct {
    ln_q_w: A,
    ln_q_b: A,
    ln_kv_w: A,
    ln_kv_b: A,
    q: Linear,
    kv: Linear,
    out: Linear,
    rms_q: ?A,
    rms_k: ?A,
    heads: u32,
    head_dim: u32,

    fn load(w: *const Weights, prefix: []const u8, dim_q: u32, dim_kv: u32, dim_qkv: u32, heads: u32) !CrossAttn {
        var buf: [256]u8 = undefined;
        const rq = w.get(try std.fmt.bufPrint(&buf, "{s}.rmsnorm_q.scale", .{prefix}));
        const rk = w.get(try std.fmt.bufPrint(&buf, "{s}.rmsnorm_k.scale", .{prefix}));
        return .{
            .ln_q_w = try getWStr(w, prefix, "layernorm_q.weight"),
            .ln_q_b = try getWStr(w, prefix, "layernorm_q.bias"),
            .ln_kv_w = try getWStr(w, prefix, "layernorm_kv.weight"),
            .ln_kv_b = try getWStr(w, prefix, "layernorm_kv.bias"),
            .q = try loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_q", .{prefix}), dim_q),
            .kv = try loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_kv", .{prefix}), dim_kv),
            .out = try loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_out", .{prefix}), dim_qkv),
            .rms_q = rq,
            .rms_k = rk,
            .heads = heads,
            .head_dim = dim_qkv / heads,
        };
    }

    fn forward(self: *const CrossAttn, sc: *Scope, query: A, key_value: A) !A {
        const dt = mlx.mlx_array_dtype(query);
        const q_in = try asLike(sc, try layerNorm32(sc, query, self.ln_q_w, self.ln_q_b, 1e-5), self.q.w);
        const kv_in = try asLike(sc, try layerNorm32(sc, key_value, self.ln_kv_w, self.ln_kv_b, 1e-5), self.kv.w);
        var q = try self.q.forward(sc, q_in);
        const kv = try self.kv.forward(sc, kv_in);
        const dim_qkv: c_int = @intCast(self.heads * self.head_dim);
        var k = try sc.slice(kv, 2, 0, dim_qkv);
        const v = try sc.slice(kv, 2, dim_qkv, dim_qkv * 2);
        if (self.rms_q) |rq| q = try rmsNorm(sc, q, rq, RMS_EPS);
        if (self.rms_k) |rk| k = try rmsNorm(sc, k, rk, RMS_EPS);

        const qh = try sc.heads(q, @intCast(self.heads), @intCast(self.head_dim));
        const kh = try sc.heads(k, @intCast(self.heads), @intCast(self.head_dim));
        const vh = try sc.heads(v, @intCast(self.heads), @intCast(self.head_dim));
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
        const attn = try sc.merge(try sc.sdpa(qh, kh, vh, scale));
        return asDtype(sc, try self.out.forward(sc, attn), dt);
    }
};

const SelfAttn = struct {
    qkv: Linear,
    out: Linear,
    rms_q: ?A,
    rms_k: ?A,
    heads: u32,
    head_dim: u32,

    fn load(w: *const Weights, prefix: []const u8, dim_in: u32, dim_qkv: u32, heads: u32) !SelfAttn {
        var buf: [256]u8 = undefined;
        const rq = w.get(try std.fmt.bufPrint(&buf, "{s}.rmsnorm_q.scale", .{prefix}));
        const rk = w.get(try std.fmt.bufPrint(&buf, "{s}.rmsnorm_k.scale", .{prefix}));
        return .{
            .qkv = try loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_qkv", .{prefix}), dim_in),
            .out = try loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_out", .{prefix}), dim_qkv),
            .rms_q = rq,
            .rms_k = rk,
            .heads = heads,
            .head_dim = dim_qkv / heads,
        };
    }

    fn forward(self: *const SelfAttn, sc: *Scope, x: A) !A {
        const dt = mlx.mlx_array_dtype(x);
        const qkv = try self.qkv.forward(sc, try asLike(sc, x, self.qkv.w));
        const d: c_int = @intCast(self.heads * self.head_dim);
        var q = try sc.slice(qkv, 2, 0, d);
        var k = try sc.slice(qkv, 2, d, d * 2);
        const v = try sc.slice(qkv, 2, d * 2, d * 3);
        if (self.rms_q) |rq| q = try rmsNorm(sc, q, rq, RMS_EPS);
        if (self.rms_k) |rk| k = try rmsNorm(sc, k, rk, RMS_EPS);

        const qh = try sc.heads(q, @intCast(self.heads), @intCast(self.head_dim));
        const kh = try sc.heads(k, @intCast(self.heads), @intCast(self.head_dim));
        const vh = try sc.heads(v, @intCast(self.heads), @intCast(self.head_dim));
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
        const attn = try sc.merge(try sc.sdpa(qh, kh, vh, scale));
        return asDtype(sc, try self.out.forward(sc, attn), dt);
    }
};

const SaSubBlock = struct {
    ln1_w: A,
    ln1_b: A,
    sa: SelfAttn,
    ln2_w: A,
    ln2_b: A,
    mlp: TimmMlp,
};

const PerceiverBlock = struct {
    ca: CrossAttn,
    ca_ln_w: A,
    ca_ln_b: A,
    ca_mlp: TimmMlp,
    sas: []SaSubBlock,
};

pub const SSLatentDecoder = struct {
    gpa: std.mem.Allocator,
    cfg: SSLatentCfg,
    input_linear: ?Linear,
    init_query: A,
    init_query_linear: Linear,
    blocks: []PerceiverBlock,
    final_norm_w: A,
    final_norm_b: A,
    final_linear: Linear,

    pub fn load(gpa: std.mem.Allocator, w: *const Weights, prefix: []const u8, cfg_in: SSLatentCfg) !SSLatentDecoder {
        var cfg = cfg_in;
        var buf: [256]u8 = undefined;
        // Infer dim_qkv from block 0's Q projection so packs with dim_qkv != dim_perceiver (e.g. 1024 vs 512) load directly.
        if (cfg.num_blocks > 0) {
            const q0_key = try std.fmt.bufPrint(&buf, "{s}.net.encoder.blocks.0.ca_layer.linear_q.weight", .{prefix});
            if (w.get(q0_key)) |q0| cfg.dim_qkv = @intCast(mlx.mlx_array_shape(q0)[0]);
        }
        const dim_token = if (cfg.add_input_linear) cfg.dim_input_linear else cfg.dim_latent;
        const input_linear: ?Linear = if (cfg.add_input_linear)
            try loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.input_linear", .{prefix}), cfg.dim_latent)
        else
            null;

        const blocks = try gpa.alloc(PerceiverBlock, cfg.num_blocks);
        var loaded_blocks: usize = 0;
        errdefer {
            for (blocks[0..loaded_blocks]) |b| gpa.free(b.sas);
            gpa.free(blocks);
        }

        const mlp_hidden = cfg.dim_perceiver * cfg.mlp_ratio;
        for (blocks, 0..) |*blk, i| {
            var pbuf: [256]u8 = undefined;
            const bp = try std.fmt.bufPrint(&pbuf, "{s}.net.encoder.blocks.{d}", .{ prefix, i });
            const sas = try gpa.alloc(SaSubBlock, cfg.num_self_attn);
            errdefer gpa.free(sas);
            for (sas, 0..) |*sb, j| {
                var sbuf: [256]u8 = undefined;
                sb.* = .{
                    .ln1_w = try getWStr(w, try std.fmt.bufPrint(&sbuf, "{s}.ln1_layers.{d}", .{ bp, j }), "weight"),
                    .ln1_b = try getWStr(w, try std.fmt.bufPrint(&sbuf, "{s}.ln1_layers.{d}", .{ bp, j }), "bias"),
                    .sa = try SelfAttn.load(w, try std.fmt.bufPrint(&sbuf, "{s}.sa_layers.{d}", .{ bp, j }), cfg.dim_perceiver, cfg.dim_qkv, cfg.num_heads),
                    .ln2_w = try getWStr(w, try std.fmt.bufPrint(&sbuf, "{s}.ln2_layers.{d}", .{ bp, j }), "weight"),
                    .ln2_b = try getWStr(w, try std.fmt.bufPrint(&sbuf, "{s}.ln2_layers.{d}", .{ bp, j }), "bias"),
                    .mlp = try TimmMlp.load(w, try std.fmt.bufPrint(&sbuf, "{s}.mlp_layers.{d}", .{ bp, j }), cfg.dim_perceiver, mlp_hidden),
                };
            }
            blk.* = .{
                .ca = try CrossAttn.load(w, try std.fmt.bufPrint(&buf, "{s}.ca_layer", .{bp}), cfg.dim_perceiver, dim_token, cfg.dim_qkv, cfg.num_heads),
                .ca_ln_w = try getWStr(w, try std.fmt.bufPrint(&buf, "{s}.ca_ln", .{bp}), "weight"),
                .ca_ln_b = try getWStr(w, try std.fmt.bufPrint(&buf, "{s}.ca_ln", .{bp}), "bias"),
                .ca_mlp = try TimmMlp.load(w, try std.fmt.bufPrint(&buf, "{s}.ca_mlp", .{bp}), cfg.dim_perceiver, mlp_hidden),
                .sas = sas,
            };
            loaded_blocks += 1;
        }

        const num_freqs = cfg.dim_perceiver / 4;
        const pos_dim = 3 + 3 * num_freqs * 2;
        return .{
            .gpa = gpa,
            .cfg = cfg,
            .input_linear = input_linear,
            .init_query = try getWStr(w, prefix, "net.init_query"),
            .init_query_linear = try loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.net.init_query_linear", .{prefix}), pos_dim),
            .blocks = blocks,
            .final_norm_w = try getWStr(w, prefix, "final_layer.norm_final.weight"),
            .final_norm_b = try getWStr(w, prefix, "final_layer.norm_final.bias"),
            .final_linear = try loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.final_layer.linear", .{prefix}), dim_token),
        };
    }

    pub fn deinit(self: *SSLatentDecoder) void {
        for (self.blocks) |b| self.gpa.free(b.sas);
        self.gpa.free(self.blocks);
        self.* = undefined;
    }

    /// Forward: `latent_tokens [1, N, dim_latent]` -> `[1, G, G, G, dim_ss_latent]` (channels-last, Z/Y/X order).
    pub fn forward(self: *const SSLatentDecoder, sc: *Scope, latent_tokens: A) !A {
        const g: usize = self.cfg.res_ss_latent;
        const n_grid = g * g * g;
        const dt = mlx.mlx_array_dtype(self.init_query);

        var kv = try asDtype(sc, latent_tokens, dt);
        if (self.input_linear) |il| kv = try il.forward(sc, kv);

        // Build ij-meshgrid in (z, y, x) order matching VectorDecoder (`learned_randn+poszyx`).
        const coords = try sc.a.alloc(f32, n_grid * 3);
        defer sc.a.free(coords);
        const step = 2.0 / @as(f32, @floatFromInt(g));
        var idx: usize = 0;
        for (0..g) |iz| {
            const z = (@as(f32, @floatFromInt(iz)) + 0.5) * step - 1.0;
            for (0..g) |iy| {
                const y = (@as(f32, @floatFromInt(iy)) + 0.5) * step - 1.0;
                for (0..g) |ix| {
                    const x = (@as(f32, @floatFromInt(ix)) + 0.5) * step - 1.0;
                    coords[idx * 3 + 0] = z;
                    coords[idx * 3 + 1] = y;
                    coords[idx * 3 + 2] = x;
                    idx += 1;
                }
            }
        }
        const pos = try sc.fromF32(coords, &.{ 1, @intCast(n_grid), 3 });
        const max_log2 = @log2(@as(f32, @floatFromInt(g))) + 1.0;
        const pe = try fourierEmbed(sc, pos, true, 0.0, max_log2, self.cfg.dim_perceiver / 4);
        const init_q = try sc.reshape(self.init_query, &.{ 1, @intCast(n_grid), @intCast(self.cfg.dim_perceiver) });
        var q = try sc.add(init_q, try self.init_query_linear.forward(sc, try asDtype(sc, pe, dt)));

        for (self.blocks) |blk| {
            q = try sc.add(q, try blk.ca.forward(sc, q, kv));
            const ca_n = try asDtype(sc, try layerNorm32(sc, q, blk.ca_ln_w, blk.ca_ln_b, LN_EPS), dt);
            q = try sc.add(q, try blk.ca_mlp.forward(sc, ca_n));
            for (blk.sas) |sb| {
                const n1 = try asDtype(sc, try layerNorm32(sc, q, sb.ln1_w, sb.ln1_b, LN_EPS), dt);
                q = try sc.add(q, try sb.sa.forward(sc, n1));
                const n2 = try asDtype(sc, try layerNorm32(sc, q, sb.ln2_w, sb.ln2_b, LN_EPS), dt);
                q = try sc.add(q, try sb.mlp.forward(sc, n2));
            }
            try mlx.check(mlx.mlx_array_eval(q));
            sc.releaseExcept(&.{ q, kv });
        }

        const out_n = try asDtype(sc, try layerNorm32(sc, q, self.final_norm_w, self.final_norm_b, LN_EPS), dt);
        const out_flat = try self.final_linear.forward(sc, out_n);
        return sc.reshape(out_flat, &.{ 1, @intCast(g), @intCast(g), @intCast(g), @intCast(self.cfg.dim_ss_latent) });
    }
};

// ── SparseStructureDecoder (shared SDK TRELLIS v1 Conv3d) ───────────────────

pub const SparseStructureDecoder = struct {
    inner: ss_dec.SsDecoder,

    pub fn load(gpa: std.mem.Allocator, w: *const Weights, prefix: []const u8) !SparseStructureDecoder {
        return .{ .inner = try ss_dec.SsDecoder.loadPrefixed(gpa, w, prefix, .float32, .{ .pre_transposed = true }) };
    }

    pub fn deinit(self: *SparseStructureDecoder) void {
        self.inner.deinit();
        self.* = undefined;
    }

    /// Forward: `[1, G, G, G, 8]` -> `[1, 4G, 4G, 4G, 1]` fp32 occupancy logits (channels-last, Z/Y/X order).
    pub fn forward(self: *const SparseStructureDecoder, sc: *Scope, ss_latent: A) !A {
        return self.inner.forwardChannelsLast(sc, ss_latent);
    }
};

// ── Occupied cell extraction ─────────────────────────────────────────────────

pub const OccupiedCells = struct {
    /// `(count * 3)` integer cells `(i, j, k)` in `(X, Y, Z)` order, lexicographic.
    ijk: []i32,
    /// `(count * 3)` world coordinates `xyz_w = (ijk + 0.5) * (2.0 / res) - 1.0`.
    xyz_w: []f32,
    count: usize,
    res: u32,

    pub fn deinit(self: *OccupiedCells, gpa: std.mem.Allocator) void {
        gpa.free(self.ijk);
        gpa.free(self.xyz_w);
        self.* = undefined;
    }
};

/// Threshold occupancy logits (`logit >= threshold`, default `0.0` <-> prob >= 0.5)
/// and permute from `(Z, Y, X)` to `(X, Y, Z)` lexicographic order.
/// Returns empty `OccupiedCells` cleanly when `count == 0`.
pub fn extractOccupied(
    gpa: std.mem.Allocator,
    logits_zyx: []const f32,
    res: u32,
    threshold: f32,
) !OccupiedCells {
    const r: usize = res;
    if (logits_zyx.len != r * r * r) return error.InvalidLogitShape;

    var ijk_list: std.ArrayList(i32) = .empty;
    errdefer ijk_list.deinit(gpa);
    var xyz_list: std.ArrayList(f32) = .empty;
    errdefer xyz_list.deinit(gpa);

    const step = 2.0 / @as(f32, @floatFromInt(res));
    for (0..r) |ix| {
        const fx = (@as(f32, @floatFromInt(ix)) + 0.5) * step - 1.0;
        for (0..r) |iy| {
            const fy = (@as(f32, @floatFromInt(iy)) + 0.5) * step - 1.0;
            for (0..r) |iz| {
                // Input layout is (Z, Y, X) contiguous.
                const val = logits_zyx[(iz * r + iy) * r + ix];
                if (val >= threshold) {
                    const fz = (@as(f32, @floatFromInt(iz)) + 0.5) * step - 1.0;
                    try ijk_list.appendSlice(gpa, &.{ @intCast(ix), @intCast(iy), @intCast(iz) });
                    try xyz_list.appendSlice(gpa, &.{ fx, fy, fz });
                }
            }
        }
    }

    const count = ijk_list.items.len / 3;
    return .{
        .ijk = try ijk_list.toOwnedSlice(gpa),
        .xyz_w = try xyz_list.toOwnedSlice(gpa),
        .count = count,
        .res = res,
    };
}

// ── Unit tests ───────────────────────────────────────────────────────────────

test "fourierEmbed shape and exact trig values" {
    const gpa = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(gpa, s);
    defer sc.deinit();

    const pos = try sc.fromF32(&.{ 0.0, 0.5, 1.0 }, &.{ 1, 3 });
    const pe = try fourierEmbed(&sc, pos, false, 0.0, 1.0, 2); // freqs = [1, 2]
    try mlx.check(mlx.mlx_array_eval(pe));
    const sh = mlx.getShape(pe);
    try std.testing.expectEqualSlices(c_int, &.{ 1, 12 }, sh);
    const d = mlx.mlx_array_data_float32(pe) orelse return error.NoData;
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 0.0)), d[0], 1e-6);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 0.5)), d[2], 1e-6);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1.0)), d[10], 1e-6);
}

test "extractOccupied permutes ZYX to XYZ and handles M==0" {
    const gpa = std.testing.allocator;
    const res: u32 = 4;
    var logits: [4 * 4 * 4]f32 = @splat(-1.0);
    // All negative => M == 0
    var empty = try extractOccupied(gpa, &logits, res, 0.0);
    defer empty.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), empty.count);

    // Set voxel (z=3, y=1, x=2) occupied => should emit ijk = (2, 1, 3)
    logits[(3 * 4 + 1) * 4 + 2] = 0.0;
    var occ = try extractOccupied(gpa, &logits, res, 0.0);
    defer occ.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), occ.count);
    try std.testing.expectEqualSlices(i32, &.{ 2, 1, 3 }, occ.ijk);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), occ.xyz_w[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.25), occ.xyz_w[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), occ.xyz_w[2], 1e-6);
}
