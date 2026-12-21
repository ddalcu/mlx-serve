//! FLiTo Gaussian decoder (`GaussianDecoderXv`) and reusable `SPointPerceiverEncoder`
//! (with localized shifted-window voxel self-attention via vectorized MLX gather/SDPA/scatter).
//! Also exports `SwiGLU`, `OutputMLP`, and `VoxelPlan` for `mesh_decoder.zig`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const scope_mod = @import("../../mlx/scope.zig");
const C = @import("common.zig");
const V = @import("voxel.zig");

const A = V.A;
const Scope = V.Scope;
const Linear = V.Linear;
const Weights = V.Weights;

pub const SH_C0: f32 = 0.28209479177387814;
pub const DEFAULT_EXPANSION: usize = 64;
pub const SHAPE_DIM: usize = 10; // 3 xyz + 4 quat + 3 scale
pub const COLOR_DIM: usize = 49; // 1 opacity + 16*3 SH
pub const SH_COEFFS: usize = 48; // 16 * 3
const MAX_WINDOWS_PER_CHUNK: usize = 4096;

// ── Shared SwiGLU & OutputMLP ────────────────────────────────────────────────

/// xformers-style SwiGLU: `w3(silu(w1(x)) * w2(x))` with pre-split `w1`/`w2`.
pub const SwiGLU = struct {
    w1: Linear,
    w2: Linear,
    w3: Linear,

    pub fn load(w: *const Weights, prefix: []const u8, in_dim: u32, hidden_dim: u32) !SwiGLU {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        var b3: [256]u8 = undefined;
        return .{
            .w1 = try V.loadLinearStr(w, try std.fmt.bufPrint(&b1, "{s}.w1", .{prefix}), in_dim),
            .w2 = try V.loadLinearStr(w, try std.fmt.bufPrint(&b2, "{s}.w2", .{prefix}), in_dim),
            .w3 = try V.loadLinearStr(w, try std.fmt.bufPrint(&b3, "{s}.w3", .{prefix}), hidden_dim),
        };
    }

    pub fn forward(self: *const SwiGLU, sc: *Scope, x: A) !A {
        return C.xformersSwiGlu(sc, x, &self.w1, &self.w2, &self.w3);
    }
};

const MlpStage = struct {
    norm_w: A,
    norm_b: A,
    mlp: SwiGLU,
};

/// `(LayerNorm(1e-6) -> SwiGLU) * num_layers -> LayerNorm(1e-6) -> Linear`.
pub const OutputMLP = struct {
    gpa: std.mem.Allocator,
    stages: []MlpStage,
    final_norm_w: A,
    final_norm_b: A,
    final_linear: Linear,

    pub fn load(gpa: std.mem.Allocator, w: *const Weights, prefix: []const u8, dim_in: u32, dim_hidden: u32) !OutputMLP {
        var buf: [256]u8 = undefined;
        var n_layers: usize = 0;
        while (w.get(try std.fmt.bufPrint(&buf, "{s}.norms.{d}.weight", .{ prefix, n_layers })) != null) n_layers += 1;

        const stages = try gpa.alloc(MlpStage, n_layers);
        errdefer gpa.free(stages);
        var cur = dim_in;
        for (stages, 0..) |*st, i| {
            var nbuf: [256]u8 = undefined;
            var mbuf: [256]u8 = undefined;
            st.* = .{
                .norm_w = try V.getWStr(w, try std.fmt.bufPrint(&nbuf, "{s}.norms.{d}", .{ prefix, i }), "weight"),
                .norm_b = try V.getWStr(w, try std.fmt.bufPrint(&nbuf, "{s}.norms.{d}", .{ prefix, i }), "bias"),
                .mlp = try SwiGLU.load(w, try std.fmt.bufPrint(&mbuf, "{s}.mlps.{d}", .{ prefix, i }), cur, dim_hidden),
            };
            cur = dim_hidden;
        }

        return .{
            .gpa = gpa,
            .stages = stages,
            .final_norm_w = try V.getWStr(w, prefix, "final_layer.norm_final.weight"),
            .final_norm_b = try V.getWStr(w, prefix, "final_layer.norm_final.bias"),
            .final_linear = try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.final_layer.linear", .{prefix}), cur),
        };
    }

    pub fn deinit(self: *OutputMLP) void {
        self.gpa.free(self.stages);
        self.* = undefined;
    }

    pub fn forward(self: *const OutputMLP, sc: *Scope, x_in: A) !A {
        const dt = mlx.mlx_array_dtype(self.final_linear.w);
        var x = try V.asDtype(sc, x_in, dt);
        for (self.stages) |st| {
            const n = try V.asDtype(sc, try V.layerNorm32(sc, x, st.norm_w, st.norm_b, V.LN_EPS), dt);
            x = try st.mlp.forward(sc, n);
        }
        const fn_x = try V.asDtype(sc, try V.layerNorm32(sc, x, self.final_norm_w, self.final_norm_b, V.LN_EPS), dt);
        return self.final_linear.forward(sc, fn_x);
    }
};

// ── Localized Voxel Window Plan ──────────────────────────────────────────────

pub const WindowChunk = struct {
    num_cells: usize,
    max_len: usize,
    /// `(num_cells * max_len)` indices into input points `[0..n)` or `n` for zero-pad.
    pad_src: []i32,
    /// `(num_cells * max_len)` 1-byte boolean mask (1 = valid, 0 = pad).
    mask: []bool,
    /// `(chunk_n)` indices into flattened `(num_cells * max_len)` SDPA output to recover valid points.
    unpad_src: []i32,
};

pub const VoxelPlan = struct {
    gpa: std.mem.Allocator,
    n: usize,
    chunks: []WindowChunk,
    /// `(n)` index mapping sorted-valid concat back to original point order.
    backward_idxs: []i32,

    pub fn deinit(self: *VoxelPlan) void {
        for (self.chunks) |c| {
            self.gpa.free(c.pad_src);
            self.gpa.free(c.mask);
            self.gpa.free(c.unpad_src);
        }
        self.gpa.free(self.chunks);
        self.gpa.free(self.backward_idxs);
        self.* = undefined;
    }
};

const KeyEntry = struct {
    key: u64,
    orig: i32,
};

fn packCellKey(cx: i32, cy: i32, cz: i32) u64 {
    // Offset coordinates to non-negative 21-bit signed range [-1e6, 1e6].
    const ox: u64 = @intCast(cx + (1 << 20));
    const oy: u64 = @intCast(cy + (1 << 20));
    const oz: u64 = @intCast(cz + (1 << 20));
    return (ox << 42) | (oy << 21) | oz;
}

/// Bucket points by `floor((xyz + shift) / cell_width)` into chunked padded attention windows.
pub fn buildVoxelPlan(
    gpa: std.mem.Allocator,
    xyz_w: []const f32,
    n: usize,
    cell_width: f32,
    shift: f32,
) !VoxelPlan {
    if (n == 0) {
        return .{
            .gpa = gpa,
            .n = 0,
            .chunks = try gpa.alloc(WindowChunk, 0),
            .backward_idxs = try gpa.alloc(i32, 0),
        };
    }

    const inv_w = 1.0 / cell_width;
    const entries = try gpa.alloc(KeyEntry, n);
    defer gpa.free(entries);
    for (0..n) |i| {
        const cx: i32 = @intFromFloat(@floor((xyz_w[i * 3 + 0] + shift) * inv_w));
        const cy: i32 = @intFromFloat(@floor((xyz_w[i * 3 + 1] + shift) * inv_w));
        const cz: i32 = @intFromFloat(@floor((xyz_w[i * 3 + 2] + shift) * inv_w));
        entries[i] = .{ .key = packCellKey(cx, cy, cz), .orig = @intCast(i) };
    }

    std.mem.sort(KeyEntry, entries, {}, struct {
        fn lessThan(_: void, a: KeyEntry, b: KeyEntry) bool {
            return if (a.key != b.key) a.key < b.key else a.orig < b.orig;
        }
    }.lessThan);

    // Find cell boundaries [start, end).
    var cell_starts: std.ArrayList(usize) = .empty;
    defer cell_starts.deinit(gpa);
    try cell_starts.append(gpa, 0);
    for (1..n) |i| {
        if (entries[i].key != entries[i - 1].key) try cell_starts.append(gpa, i);
    }
    const num_cells = cell_starts.items.len;
    try cell_starts.append(gpa, n);

    const backward = try gpa.alloc(i32, n);
    errdefer gpa.free(backward);
    for (0..n) |sorted_pos| backward[@intCast(entries[sorted_pos].orig)] = @intCast(sorted_pos);

    const num_chunks = (num_cells + MAX_WINDOWS_PER_CHUNK - 1) / MAX_WINDOWS_PER_CHUNK;
    const chunks = try gpa.alloc(WindowChunk, num_chunks);
    var built: usize = 0;
    errdefer {
        for (chunks[0..built]) |c| {
            gpa.free(c.pad_src);
            gpa.free(c.mask);
            gpa.free(c.unpad_src);
        }
        gpa.free(chunks);
    }

    for (0..num_chunks) |ci| {
        const c0 = ci * MAX_WINDOWS_PER_CHUNK;
        const c1 = @min(num_cells, c0 + MAX_WINDOWS_PER_CHUNK);
        const nc = c1 - c0;
        var max_len: usize = 0;
        var chunk_n: usize = 0;
        for (c0..c1) |c| {
            const cl = cell_starts.items[c + 1] - cell_starts.items[c];
            if (cl > max_len) max_len = cl;
            chunk_n += cl;
        }

        const total_pad = nc * max_len;
        const pad_src = try gpa.alloc(i32, total_pad);
        errdefer gpa.free(pad_src);
        @memset(pad_src, @intCast(n)); // sentinel row n holds zeros

        const mask = try gpa.alloc(bool, total_pad);
        errdefer gpa.free(mask);
        @memset(mask, false);

        const unpad_src = try gpa.alloc(i32, chunk_n);
        errdefer gpa.free(unpad_src);

        var out_pos: usize = 0;
        for (0..nc) |li| {
            const s = cell_starts.items[c0 + li];
            const e = cell_starts.items[c0 + li + 1];
            for (s..e, 0..) |si, j| {
                const flat = li * max_len + j;
                pad_src[flat] = entries[si].orig;
                mask[flat] = true;
                unpad_src[out_pos] = @intCast(flat);
                out_pos += 1;
            }
        }

        chunks[ci] = .{
            .num_cells = nc,
            .max_len = max_len,
            .pad_src = pad_src,
            .mask = mask,
            .unpad_src = unpad_src,
        };
        built += 1;
    }

    return .{
        .gpa = gpa,
        .n = n,
        .chunks = chunks,
        .backward_idxs = backward,
    };
}

// ── Reusable SPointPerceiverEncoder ──────────────────────────────────────────

pub const SPointCfg = struct {
    dim_latent: u32 = 512,
    dim_token: u32 = 32,
    num_blocks: u32 = 6,
    num_self_attn: u32 = 2,
    num_heads: u32 = 8,
    mlp_ratio: u32 = 4,
    cell_width: f32 = 0.25,
    add_kv_linear: bool = true,
};

const SPointCrossAttn = struct {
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

    fn load(w: *const Weights, prefix: []const u8, dim_q: u32, dim_kv: u32, dim_qkv: u32, heads: u32) !SPointCrossAttn {
        var buf: [256]u8 = undefined;
        return .{
            .ln_q_w = try V.getWStr(w, prefix, "layernorm_q.weight"),
            .ln_q_b = try V.getWStr(w, prefix, "layernorm_q.bias"),
            .ln_kv_w = try V.getWStr(w, prefix, "layernorm_kv.weight"),
            .ln_kv_b = try V.getWStr(w, prefix, "layernorm_kv.bias"),
            .q = try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_q", .{prefix}), dim_q),
            .kv = try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_kv", .{prefix}), dim_kv),
            .out = try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_out", .{prefix}), dim_qkv),
            .rms_q = w.get(try std.fmt.bufPrint(&buf, "{s}.rmsnorm_q.scale", .{prefix})),
            .rms_k = w.get(try std.fmt.bufPrint(&buf, "{s}.rmsnorm_k.scale", .{prefix})),
            .heads = heads,
            .head_dim = dim_qkv / heads,
        };
    }

    fn forward(self: *const SPointCrossAttn, sc: *Scope, query: A, key_value: A) !A {
        // query: [M, dim_q], key_value: [N, dim_kv]
        const dt = mlx.mlx_array_dtype(query);
        const q_in = try V.asLike(sc, try V.layerNorm32(sc, query, self.ln_q_w, self.ln_q_b, 1e-5), self.q.w);
        const kv_in = try V.asLike(sc, try V.layerNorm32(sc, key_value, self.ln_kv_w, self.ln_kv_b, 1e-5), self.kv.w);
        var q = try self.q.forward(sc, q_in);
        const kv = try self.kv.forward(sc, kv_in);
        const d: c_int = @intCast(self.heads * self.head_dim);
        var k = try sc.slice(kv, 1, 0, d);
        const v = try sc.slice(kv, 1, d, d * 2);
        if (self.rms_q) |rq| q = try V.rmsNorm(sc, q, rq, V.RMS_EPS);
        if (self.rms_k) |rk| k = try V.rmsNorm(sc, k, rk, V.RMS_EPS);

        const qsh = mlx.getShape(q);
        const ksh = mlx.getShape(k);
        const h: c_int = @intCast(self.heads);
        const dh: c_int = @intCast(self.head_dim);
        const qh = try sc.transpose(try sc.reshape(q, &.{ 1, qsh[0], h, dh }), &.{ 0, 2, 1, 3 });
        const kh = try sc.transpose(try sc.reshape(k, &.{ 1, ksh[0], h, dh }), &.{ 0, 2, 1, 3 });
        const vh = try sc.transpose(try sc.reshape(v, &.{ 1, ksh[0], h, dh }), &.{ 0, 2, 1, 3 });
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
        const attn = try sc.reshape(try sc.transpose(try sc.sdpa(qh, kh, vh, scale), &.{ 0, 2, 1, 3 }), &.{ qsh[0], d });
        return V.asDtype(sc, try self.out.forward(sc, attn), dt);
    }
};

const SPointSelfAttn = struct {
    qkv: Linear,
    out: Linear,
    rms_q: ?A,
    rms_k: ?A,
    heads: u32,
    head_dim: u32,

    fn load(w: *const Weights, prefix: []const u8, dim_in: u32, dim_qkv: u32, heads: u32) !SPointSelfAttn {
        var buf: [256]u8 = undefined;
        return .{
            .qkv = try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_qkv", .{prefix}), dim_in),
            .out = try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.linear_out", .{prefix}), dim_qkv),
            .rms_q = w.get(try std.fmt.bufPrint(&buf, "{s}.rmsnorm_q.scale", .{prefix})),
            .rms_k = w.get(try std.fmt.bufPrint(&buf, "{s}.rmsnorm_k.scale", .{prefix})),
            .heads = heads,
            .head_dim = dim_qkv / heads,
        };
    }

    fn forwardWindowed(self: *const SPointSelfAttn, sc: *Scope, x: A, plan: *const VoxelPlan) !A {
        // x: [M, dim_in]
        const dt = mlx.mlx_array_dtype(x);
        const qkv = try self.qkv.forward(sc, try V.asLike(sc, x, self.qkv.w));
        const d: c_int = @intCast(self.heads * self.head_dim);
        var q = try sc.slice(qkv, 1, 0, d);
        var k = try sc.slice(qkv, 1, d, d * 2);
        const v = try sc.slice(qkv, 1, d * 2, d * 3);
        if (self.rms_q) |rq| q = try V.rmsNorm(sc, q, rq, V.RMS_EPS);
        if (self.rms_k) |rk| k = try V.rmsNorm(sc, k, rk, V.RMS_EPS);

        const attn = try voxelAttention(sc, q, k, v, self.heads, self.head_dim, plan);
        return V.asDtype(sc, try self.out.forward(sc, attn), dt);
    }
};

/// Localized shifted-window voxel attention:
/// `q, k, v`: `[M, H*Dh]`, returns `[M, H*Dh]` in original point order.
pub fn voxelAttention(
    sc: *Scope,
    q: A,
    k: A,
    v: A,
    heads: u32,
    head_dim: u32,
    plan: *const VoxelPlan,
) !A {
    if (plan.n == 0) return q;
    const dt = mlx.mlx_array_dtype(q);
    const d_c: c_int = @intCast(heads * head_dim);
    const h_c: c_int = @intCast(heads);
    const dh_c: c_int = @intCast(head_dim);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    // Append a single zero sentinel row at index `n` for padded gather slots.
    const zero_row = try sc.zeros(&.{ 1, d_c }, dt);
    const q_pad = try sc.concat(&.{ q, zero_row }, 0);
    const k_pad = try sc.concat(&.{ k, zero_row }, 0);
    const v_pad = try sc.concat(&.{ v, zero_row }, 0);

    const out_parts = try sc.a.alloc(A, plan.chunks.len);
    defer sc.a.free(out_parts);

    for (plan.chunks, 0..) |chunk, ci| {
        const nc: c_int = @intCast(chunk.num_cells);
        const ml: c_int = @intCast(chunk.max_len);
        const src_ids = try sc.fromI32(chunk.pad_src, &.{@intCast(chunk.pad_src.len)});
        const qc = try sc.transpose(try sc.reshape(try sc.take(q_pad, src_ids), &.{ nc, ml, h_c, dh_c }), &.{ 0, 2, 1, 3 });
        const kc = try sc.transpose(try sc.reshape(try sc.take(k_pad, src_ids), &.{ nc, ml, h_c, dh_c }), &.{ 0, 2, 1, 3 });
        const vc = try sc.transpose(try sc.reshape(try sc.take(v_pad, src_ids), &.{ nc, ml, h_c, dh_c }), &.{ 0, 2, 1, 3 });

        const mask_arr = try sc.keep(mlx.mlx_array_new_data(chunk.mask.ptr, &[_]c_int{ nc, 1, 1, ml }, 4, .bool_));
        const oc = try sc.sdpaMasked(qc, kc, vc, scale, mask_arr);
        const oc_flat = try sc.reshape(try sc.transpose(oc, &.{ 0, 2, 1, 3 }), &.{ nc * ml, d_c });

        const unpad_ids = try sc.fromI32(chunk.unpad_src, &.{@intCast(chunk.unpad_src.len)});
        out_parts[ci] = try sc.take(oc_flat, unpad_ids);
    }

    const sorted_out = if (out_parts.len == 1) out_parts[0] else try sc.concat(out_parts, 0);
    const back_ids = try sc.fromI32(plan.backward_idxs, &.{@intCast(plan.backward_idxs.len)});
    return sc.take(sorted_out, back_ids);
}

const SPointSaSub = struct {
    ln1_w: A,
    ln1_b: A,
    sa: SPointSelfAttn,
    ln2_w: A,
    ln2_b: A,
    mlp: SwiGLU,
};

const SPointBlock = struct {
    kv_linear: ?Linear,
    ca: SPointCrossAttn,
    ca_ln_w: A,
    ca_ln_b: A,
    ca_mlp: SwiGLU,
    sas: []SPointSaSub,
};

pub const SPointPerceiverEncoder = struct {
    gpa: std.mem.Allocator,
    cfg: SPointCfg,
    blocks: []SPointBlock,

    pub fn load(gpa: std.mem.Allocator, w: *const Weights, prefix: []const u8, cfg: SPointCfg) !SPointPerceiverEncoder {
        const blocks = try gpa.alloc(SPointBlock, cfg.num_blocks);
        var loaded: usize = 0;
        errdefer {
            for (blocks[0..loaded]) |b| gpa.free(b.sas);
            gpa.free(blocks);
        }

        const mlp_hidden = cfg.dim_latent * cfg.mlp_ratio;
        for (blocks, 0..) |*blk, i| {
            var pbuf: [256]u8 = undefined;
            var tmp: [256]u8 = undefined;
            const bp = try std.fmt.bufPrint(&pbuf, "{s}.blocks.{d}", .{ prefix, i });
            const kv_lin: ?Linear = if (cfg.add_kv_linear)
                try V.loadLinearStr(w, try std.fmt.bufPrint(&tmp, "{s}.kv_linear", .{bp}), cfg.dim_token)
            else
                null;
            const sas = try gpa.alloc(SPointSaSub, cfg.num_self_attn);
            errdefer gpa.free(sas);
            for (sas, 0..) |*sb, j| {
                var sbuf: [256]u8 = undefined;
                sb.* = .{
                    .ln1_w = try V.getWStr(w, try std.fmt.bufPrint(&sbuf, "{s}.ln1_layers.{d}", .{ bp, j }), "weight"),
                    .ln1_b = try V.getWStr(w, try std.fmt.bufPrint(&sbuf, "{s}.ln1_layers.{d}", .{ bp, j }), "bias"),
                    .sa = try SPointSelfAttn.load(w, try std.fmt.bufPrint(&sbuf, "{s}.sa_layers.{d}", .{ bp, j }), cfg.dim_latent, cfg.dim_latent, cfg.num_heads),
                    .ln2_w = try V.getWStr(w, try std.fmt.bufPrint(&sbuf, "{s}.ln2_layers.{d}", .{ bp, j }), "weight"),
                    .ln2_b = try V.getWStr(w, try std.fmt.bufPrint(&sbuf, "{s}.ln2_layers.{d}", .{ bp, j }), "bias"),
                    .mlp = try SwiGLU.load(w, try std.fmt.bufPrint(&sbuf, "{s}.mlp_layers.{d}", .{ bp, j }), cfg.dim_latent, mlp_hidden),
                };
            }
            blk.* = .{
                .kv_linear = kv_lin,
                .ca = try SPointCrossAttn.load(w, try std.fmt.bufPrint(&tmp, "{s}.ca_layer", .{bp}), cfg.dim_latent, cfg.dim_token, cfg.dim_latent, cfg.num_heads),
                .ca_ln_w = try V.getWStr(w, try std.fmt.bufPrint(&tmp, "{s}.ca_ln", .{bp}), "weight"),
                .ca_ln_b = try V.getWStr(w, try std.fmt.bufPrint(&tmp, "{s}.ca_ln", .{bp}), "bias"),
                .ca_mlp = try SwiGLU.load(w, try std.fmt.bufPrint(&tmp, "{s}.ca_mlp", .{bp}), cfg.dim_latent, mlp_hidden),
                .sas = sas,
            };
            loaded += 1;
        }

        return .{ .gpa = gpa, .cfg = cfg, .blocks = blocks };
    }

    pub fn deinit(self: *SPointPerceiverEncoder) void {
        for (self.blocks) |b| self.gpa.free(b.sas);
        self.gpa.free(self.blocks);
        self.* = undefined;
    }

    /// Run all perceiver blocks with shifted-window localized voxel self-attention:
    /// `sa_idx % 2 == 0` uses shift `0.0`, `sa_idx % 2 == 1` uses shift `0.5 * cell_width`.
    pub fn forward(
        self: *const SPointPerceiverEncoder,
        sc: *Scope,
        input_tokens: A,
        latent_init: A,
        xyz_w: []const f32,
        n_points: usize,
    ) !A {
        var plan0 = try buildVoxelPlan(sc.a, xyz_w, n_points, self.cfg.cell_width, 0.0);
        defer plan0.deinit();
        var plan1 = try buildVoxelPlan(sc.a, xyz_w, n_points, self.cfg.cell_width, 0.5 * self.cfg.cell_width);
        defer plan1.deinit();

        const dt = mlx.mlx_array_dtype(latent_init);
        const tokens = try V.asDtype(sc, input_tokens, dt);
        var q = latent_init;

        for (self.blocks) |blk| {
            const kv = if (blk.kv_linear) |kl| try kl.forward(sc, tokens) else tokens;
            q = try sc.add(q, try blk.ca.forward(sc, q, kv));
            const ca_n = try V.asDtype(sc, try V.layerNorm32(sc, q, blk.ca_ln_w, blk.ca_ln_b, V.LN_EPS), dt);
            q = try sc.add(q, try blk.ca_mlp.forward(sc, ca_n));

            for (blk.sas, 0..) |sb, j| {
                const plan = if (j % 2 == 0) &plan0 else &plan1;
                const n1 = try V.asDtype(sc, try V.layerNorm32(sc, q, sb.ln1_w, sb.ln1_b, V.LN_EPS), dt);
                q = try sc.add(q, try sb.sa.forwardWindowed(sc, n1, plan));
                const n2 = try V.asDtype(sc, try V.layerNorm32(sc, q, sb.ln2_w, sb.ln2_b, V.LN_EPS), dt);
                q = try sc.add(q, try sb.mlp.forward(sc, n2));
            }
            try mlx.check(mlx.mlx_array_eval(q));
            sc.releaseExcept(&.{ q, tokens });
        }
        return q;
    }
};

// ── GaussianDecoderXv ────────────────────────────────────────────────────────

pub const GaussianCfg = struct {
    dim_latent: u32 = 32,
    perceiver_dim: u32 = 512,
    num_heads: u32 = 8,
    num_blocks: u32 = 6,
    num_self_attn: u32 = 2,
    mlp_ratio: u32 = 4,
    gs_expansion_ratio: u32 = 64,
    cell_width: f32 = 0.25,
    pos_num_freqs: u32 = 32,
    pos_max_freq_log2: f32 = 12.0,
    region_scaling: f32 = 0.05,
    scaling_scalar: f32 = 0.01,
    min_scaling: f32 = 0.001,
    opacity_logit_bias: f32 = 0.1,
};

/// Decoded Gaussians in FLiTo's native Z-up world frame `[-1, 1]`.
/// Ready for `flexicubes.bakeVertexRgb` AND `sdk/mesh/splat.zig` (`writeGlb` / `writeDiscGlb` / `writePly`).
pub const Gaussians = struct {
    n: usize,
    xyz: []f32, // (n * 3) world positions
    rot: []f32, // (n * 4) unit quaternions (w, x, y, z)
    scale: []f32, // (n * 3) positive scales
    opacity: []f32, // (n) in [0, 1]
    dc: []f32, // (n * 3) raw SH degree-0 DC coefficients
    rgb: []f32, // (n * 3) SH2RGB(dc) clamped to [0, 1]
    sh: []f32, // (n * 48) full 16x3 SH coefficients

    pub fn deinit(self: *Gaussians, gpa: std.mem.Allocator) void {
        gpa.free(self.xyz);
        gpa.free(self.rot);
        gpa.free(self.scale);
        gpa.free(self.opacity);
        gpa.free(self.dc);
        gpa.free(self.rgb);
        gpa.free(self.sh);
        self.* = undefined;
    }
};

pub const GaussianDecoderXv = struct {
    gpa: std.mem.Allocator,
    cfg: GaussianCfg,
    point_linear: Linear,
    point_mlp: ?OutputMLP,
    perceiver: SPointPerceiverEncoder,
    shape_mlp: OutputMLP,
    color_mlp: OutputMLP,

    pub fn load(gpa: std.mem.Allocator, w: *const Weights, prefix: []const u8, cfg: GaussianCfg) !GaussianDecoderXv {
        var buf: [256]u8 = undefined;
        const pos_dim: u32 = 3 + 3 * cfg.pos_num_freqs * 2;
        const point_linear = try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.point_linear", .{prefix}), pos_dim);

        const pmlp_key = try std.fmt.bufPrint(&buf, "{s}.point_mlp.final_layer.linear.weight", .{prefix});
        var point_mlp: ?OutputMLP = if (w.get(pmlp_key) != null)
            try OutputMLP.load(gpa, w, try std.fmt.bufPrint(&buf, "{s}.point_mlp", .{prefix}), cfg.perceiver_dim, cfg.perceiver_dim)
        else
            null;
        errdefer if (point_mlp) |*pm| pm.deinit();

        var perceiver = try SPointPerceiverEncoder.load(gpa, w, try std.fmt.bufPrint(&buf, "{s}.perceiver", .{prefix}), .{
            .dim_latent = cfg.perceiver_dim,
            .dim_token = cfg.dim_latent,
            .num_blocks = cfg.num_blocks,
            .num_self_attn = cfg.num_self_attn,
            .num_heads = cfg.num_heads,
            .mlp_ratio = cfg.mlp_ratio,
            .cell_width = cfg.cell_width,
            .add_kv_linear = true,
        });
        errdefer perceiver.deinit();

        var shape_mlp = try OutputMLP.load(gpa, w, try std.fmt.bufPrint(&buf, "{s}.gs_output_shape_mlp", .{prefix}), cfg.perceiver_dim, cfg.perceiver_dim);
        errdefer shape_mlp.deinit();

        const color_mlp = try OutputMLP.load(gpa, w, try std.fmt.bufPrint(&buf, "{s}.gs_output_color_mlp", .{prefix}), cfg.perceiver_dim, cfg.perceiver_dim);

        return .{
            .gpa = gpa,
            .cfg = cfg,
            .point_linear = point_linear,
            .point_mlp = point_mlp,
            .perceiver = perceiver,
            .shape_mlp = shape_mlp,
            .color_mlp = color_mlp,
        };
    }

    pub fn deinit(self: *GaussianDecoderXv) void {
        if (self.point_mlp) |*pm| pm.deinit();
        self.perceiver.deinit();
        self.shape_mlp.deinit();
        self.color_mlp.deinit();
        self.* = undefined;
    }

    /// Decode Gaussians for `m` occupied cells (`xyz_w`: `m * 3`).
    /// `latent`: `[N, dim_latent]` (2D packed latent tokens).
    pub fn decode(
        self: *const GaussianDecoderXv,
        sc: *Scope,
        latent: A,
        xyz_w: []const f32,
        m: usize,
    ) !Gaussians {
        const exp: usize = self.cfg.gs_expansion_ratio;
        const n_gs = m * exp;
        if (m == 0) {
            return .{
                .n = 0,
                .xyz = try self.gpa.alloc(f32, 0),
                .rot = try self.gpa.alloc(f32, 0),
                .scale = try self.gpa.alloc(f32, 0),
                .opacity = try self.gpa.alloc(f32, 0),
                .dc = try self.gpa.alloc(f32, 0),
                .rgb = try self.gpa.alloc(f32, 0),
                .sh = try self.gpa.alloc(f32, 0),
            };
        }

        const dt = mlx.mlx_array_dtype(self.point_linear.w);
        const pos = try sc.fromF32(xyz_w, &.{ @intCast(m), 3 });
        const pe = try V.fourierEmbed(sc, pos, false, 0.0, self.cfg.pos_max_freq_log2, self.cfg.pos_num_freqs);
        const feat_in = try V.asDtype(sc, try sc.concat(&.{ pos, pe }, 1), dt);
        var query = try self.point_linear.forward(sc, feat_in);
        if (self.point_mlp) |pm| query = try pm.forward(sc, query);

        const q_out = try self.perceiver.forward(sc, latent, query, xyz_w, m);
        const shape_raw = try V.asDtype(sc, try self.shape_mlp.forward(sc, q_out), .float32);
        const color_raw = try V.asDtype(sc, try self.color_mlp.forward(sc, q_out), .float32);
        try mlx.check(mlx.mlx_array_eval(shape_raw));
        try mlx.check(mlx.mlx_array_eval(color_raw));

        const sdata = mlx.mlx_array_data_float32(shape_raw) orelse return error.NoData;
        const cdata = mlx.mlx_array_data_float32(color_raw) orelse return error.NoData;

        const xyz = try self.gpa.alloc(f32, n_gs * 3);
        errdefer self.gpa.free(xyz);
        const rot = try self.gpa.alloc(f32, n_gs * 4);
        errdefer self.gpa.free(rot);
        const scale = try self.gpa.alloc(f32, n_gs * 3);
        errdefer self.gpa.free(scale);
        const opacity = try self.gpa.alloc(f32, n_gs);
        errdefer self.gpa.free(opacity);
        const dc = try self.gpa.alloc(f32, n_gs * 3);
        errdefer self.gpa.free(dc);
        const rgb = try self.gpa.alloc(f32, n_gs * 3);
        errdefer self.gpa.free(rgb);
        const sh = try self.gpa.alloc(f32, n_gs * SH_COEFFS);
        errdefer self.gpa.free(sh);

        const reg = self.cfg.region_scaling;
        const sc_scalar = self.cfg.scaling_scalar;
        const min_sc2 = self.cfg.min_scaling * self.cfg.min_scaling;
        const op_bias = self.cfg.opacity_logit_bias;

        for (0..m) |cell| {
            const cx = xyz_w[cell * 3 + 0];
            const cy = xyz_w[cell * 3 + 1];
            const cz = xyz_w[cell * 3 + 2];
            for (0..exp) |k| {
                const g = cell * exp + k;
                const sr = sdata[g * SHAPE_DIM ..];
                const cr = cdata[g * COLOR_DIM ..];

                xyz[g * 3 + 0] = (sigmoid(sr[0]) * 2.0 - 1.0) * reg + cx;
                xyz[g * 3 + 1] = (sigmoid(sr[1]) * 2.0 - 1.0) * reg + cy;
                xyz[g * 3 + 2] = (sigmoid(sr[2]) * 2.0 - 1.0) * reg + cz;

                const qw = sr[3];
                const qx = sr[4];
                const qy = sr[5];
                const qz = sr[6];
                const inv_n = 1.0 / @max(@sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1e-12);
                rot[g * 4 + 0] = qw * inv_n;
                rot[g * 4 + 1] = qx * inv_n;
                rot[g * 4 + 2] = qy * inv_n;
                rot[g * 4 + 3] = qz * inv_n;

                for (0..3) |a| {
                    const s = sigmoid(sr[7 + a]) * sc_scalar;
                    scale[g * 3 + a] = @sqrt(s * s + min_sc2);
                }

                opacity[g] = sigmoid(cr[0] + op_bias);
                for (0..3) |a| {
                    const d = cr[1 + a];
                    dc[g * 3 + a] = d;
                    rgb[g * 3 + a] = std.math.clamp(d * SH_C0 + 0.5, 0.0, 1.0);
                }
                @memcpy(sh[g * SH_COEFFS ..][0..SH_COEFFS], cr[1..][0..SH_COEFFS]);
            }
        }

        return .{
            .n = n_gs,
            .xyz = xyz,
            .rot = rot,
            .scale = scale,
            .opacity = opacity,
            .dc = dc,
            .rgb = rgb,
            .sh = sh,
        };
    }
};

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

// ── Unit tests ───────────────────────────────────────────────────────────────

test "localized voxel attention round-trip matches per-window naive SDPA" {
    const gpa = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(gpa, s);
    defer sc.deinit();

    // 4 points: p0 and p2 share cell (0,0,0), p1 is alone in (1,0,0), p3 is in (0,1,0).
    const xyz = [_]f32{
        0.02, 0.02, 0.02, // p0 -> cell 0,0,0
        0.30, 0.02, 0.02, // p1 -> cell 1,0,0
        0.05, 0.01, 0.03, // p2 -> cell 0,0,0
        0.02, 0.30, 0.02, // p3 -> cell 0,1,0
    };
    var plan = try buildVoxelPlan(gpa, &xyz, 4, 0.25, 0.0);
    defer plan.deinit();

    // 1 head, head_dim = 2
    const q = try sc.fromF32(&.{ 1, 0, 0, 1, 0, 1, 1, 1 }, &.{ 4, 2 });
    const k = try sc.fromF32(&.{ 1, 0, 0, 1, 0, 1, 1, 1 }, &.{ 4, 2 });
    const v = try sc.fromF32(&.{ 10, 0, 20, 30, 0, 40, 50, 60 }, &.{ 4, 2 });

    const out = try voxelAttention(&sc, q, k, v, 1, 2, &plan);
    try mlx.check(mlx.mlx_array_eval(out));
    const d = mlx.mlx_array_data_float32(out) orelse return error.NoData;

    // Singleton windows p1 and p3 must return their own value vectors exactly!
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), d[1 * 2 + 0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), d[1 * 2 + 1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), d[3 * 2 + 0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 60.0), d[3 * 2 + 1], 1e-4);

    // Shared window (p0, p2): q0=[1,0], k0=[1,0], k2=[0,1], scale=1/sqrt(2)
    const sc_f: f32 = 1.0 / @sqrt(2.0);
    const w00 = @exp(sc_f);
    const w02 = @exp(@as(f32, 0.0));
    const denom = w00 + w02;
    try std.testing.expectApproxEqAbs((w00 * 10.0) / denom, d[0 * 2 + 0], 1e-4);
    try std.testing.expectApproxEqAbs((w02 * 40.0) / denom, d[0 * 2 + 1], 1e-4);
}
