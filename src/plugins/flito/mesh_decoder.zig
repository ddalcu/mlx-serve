//! FLiTo SDF mesh decoder (`MeshDecoder_v2`):
//!   - Reuses `SPointPerceiverEncoder` from `gs_decoder.zig` on fine-tuned occupied voxels.
//!   - 2 × `SubdivideBlock3d` (64³ -> 128³ -> 256³) using `SparseGroupNorm32`, `sdk/mesh/sparse.zig`
//!     8× subdivision and chunked gather-matmul `Conv3` (`[Co, 3, 3, 3, Ci]`).
//!   - `out_layer` (`64 -> 101`) ready for `flexicubes.extractMesh`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const sp = @import("../../sdk/mesh/sparse.zig");
const V = @import("voxel.zig");
const GS = @import("gs_decoder.zig");

const A = V.A;
const Scope = V.Scope;
const Linear = V.Linear;
const Weights = V.Weights;

pub const GN_EPS: f32 = 1e-5;

/// `SparseGroupNorm32` for a single batch element: `feats [N, C]` normalized over `(N, C/G)` per group in fp32.
pub fn sparseGroupNorm32(sc: *Scope, feats: A, weight: A, bias: A, num_groups: u32, eps: f32) !A {
    const sh = mlx.getShape(feats);
    const n: c_int = sh[0];
    const c: c_int = sh[1];
    const g: c_int = @intCast(num_groups);
    const cpg: c_int = @divExact(c, g);
    const dt = mlx.mlx_array_dtype(feats);

    const xf = try V.asDtype(sc, feats, .float32);
    // [N, C] -> [N, G, C/G] -> [G, N, C/G] -> [G, N * C/G]
    var h = try sc.reshape(xf, &.{ n, g, cpg });
    h = try sc.transpose(h, &.{ 1, 0, 2 });
    h = try sc.reshape(h, &.{ g, n * cpg });

    const none = A{ .ctx = null };
    h = try sc.layerNorm(h, none, none, eps);

    // [G, N, C/G] -> [N, G, C/G] -> [N, C]
    h = try sc.reshape(h, &.{ g, n, cpg });
    h = try sc.transpose(h, &.{ 1, 0, 2 });
    h = try sc.reshape(h, &.{ n, c });

    const wf = try V.asDtype(sc, weight, .float32);
    const bf = try V.asDtype(sc, bias, .float32);
    return V.asDtype(sc, try sc.add(try sc.mul(h, wf), bf), dt);
}

/// Subdivide all voxels in `[n, 4]` coords into `8*n` child coordinates using `sdk/mesh/sparse.zig`.
fn subdivideAll(gpa: std.mem.Allocator, coords4: []const i32) !sp.Voxels {
    const n = coords4.len / 4;
    const keep = try gpa.alloc(bool, n * 8);
    defer gpa.free(keep);
    @memset(keep, true);
    const ch = try sp.subdivide(gpa, coords4, keep);
    gpa.free(ch.gather);
    return .{ .coords = ch.coords };
}

fn loadConv3(w: *const Weights, prefix: []const u8, suffix: []const u8) !sp.Conv3 {
    var buf: [256]u8 = undefined;
    const w_key = try std.fmt.bufPrint(&buf, "{s}.weight", .{suffix});
    const wt = try V.getWStr(w, prefix, w_key);
    const sh = mlx.getShape(wt);
    if (sh.len != 5 or sh[1] != 3 or sh[2] != 3 or sh[3] != 3) return error.BadConvShape;
    const b_key = try std.fmt.bufPrint(&buf, "{s}.bias", .{suffix});
    return .{
        .w = wt,
        .b = try V.getWStr(w, prefix, b_key),
        .co = @intCast(sh[0]),
        .ci = @intCast(sh[4]),
    };
}

/// Repeat voxel features 8× along axis 0: `[N, C] -> [8*N, C]`.
fn repeatFeats8(sc: *Scope, feats: A) !A {
    const sh = mlx.getShape(feats);
    const n = sh[0];
    const c = sh[1];
    const exp = try sc.reshape(feats, &.{ n, 1, c });
    const b = try sc.broadcast(exp, &.{ n, 8, c });
    return sc.reshape(b, &.{ n * 8, c });
}

// ── SubdivideBlock3d ─────────────────────────────────────────────────────────

const SubdivideBlock = struct {
    act_gn_w: A,
    act_gn_b: A,
    conv1: sp.Conv3, // [Co, 3, 3, 3, Ci]
    gn_w: A,
    gn_b: A,
    conv2: sp.Conv3, // [Co, 3, 3, 3, Co]
    skip: ?Linear, // pre-reshaped (Co, Ci)
    num_groups: u32,

    fn load(w: *const Weights, prefix: []const u8, in_ch: u32, num_groups: u32) !SubdivideBlock {
        var buf: [256]u8 = undefined;
        const skip_key = try std.fmt.bufPrint(&buf, "{s}.skip_connection.conv.weight", .{prefix});
        const skip: ?Linear = if (w.get(skip_key) != null)
            try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.skip_connection.conv", .{prefix}), in_ch)
        else
            null;
        return .{
            .act_gn_w = try V.getWStr(w, prefix, "act_layers.0.weight"),
            .act_gn_b = try V.getWStr(w, prefix, "act_layers.0.bias"),
            .conv1 = try loadConv3(w, prefix, "out_layers.0.conv"),
            .gn_w = try V.getWStr(w, prefix, "out_layers.1.weight"),
            .gn_b = try V.getWStr(w, prefix, "out_layers.1.bias"),
            .conv2 = try loadConv3(w, prefix, "out_layers.3.conv"),
            .skip = skip,
            .num_groups = num_groups,
        };
    }

    fn forward(self: *const SubdivideBlock, sc: *Scope, x: A, child_nbr: A) !A {
        // Compute skip BEFORE 8x repeat (8x fewer flops, mathematically identical).
        const skip_parent = if (self.skip) |sk| try sk.forward(sc, x) else x;
        const skip = try repeatFeats8(sc, skip_parent);

        const h_gn = try sparseGroupNorm32(sc, x, self.act_gn_w, self.act_gn_b, self.num_groups, GN_EPS);
        var h = try repeatFeats8(sc, try sc.silu(h_gn));
        h = try self.conv1.forward(sc, h, child_nbr);
        h = try sparseGroupNorm32(sc, h, self.gn_w, self.gn_b, self.num_groups, GN_EPS);
        h = try self.conv2.forward(sc, try sc.silu(h), child_nbr);
        return sc.add(h, skip);
    }
};

// ── MeshDecoder_v2 ───────────────────────────────────────────────────────────

pub const MeshCfg = struct {
    dim_latent: u32 = 32,
    grid_size: u32 = 64,
    perceiver_dim: u32 = 512,
    num_heads: u32 = 16,
    num_blocks: u32 = 6,
    num_self_attn: u32 = 2,
    mlp_ratio: u32 = 4,
    pos_num_freqs: u32 = 32,
    pos_max_freq_log2: f32 = 12.0,
    out_channels: u32 = 101,
    num_groups: u32 = 32,
};

pub const SparseOutput = struct {
    /// `(num_voxels * 3)` integer voxel coordinates at `res` (`4 * grid_size`).
    coords: []i32,
    /// `(num_voxels * channels)` float32 FlexiCubes features.
    feats: []f32,
    num_voxels: usize,
    channels: usize,
    res: u32,

    pub fn deinit(self: *SparseOutput, gpa: std.mem.Allocator) void {
        gpa.free(self.coords);
        gpa.free(self.feats);
        self.* = undefined;
    }
};

pub const MeshDecoderV2 = struct {
    gpa: std.mem.Allocator,
    cfg: MeshCfg,
    point_linear: Linear,
    point_mlp: ?GS.OutputMLP,
    perceiver: GS.SPointPerceiverEncoder,
    upsample: [2]SubdivideBlock,
    out_layer: Linear,

    pub fn load(gpa: std.mem.Allocator, w: *const Weights, prefix: []const u8, cfg: MeshCfg) !MeshDecoderV2 {
        var buf: [256]u8 = undefined;
        const pos_dim: u32 = 3 + 3 * cfg.pos_num_freqs * 2;
        const point_linear = try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.point_linear", .{prefix}), pos_dim);

        const pmlp_key = try std.fmt.bufPrint(&buf, "{s}.point_mlp.final_layer.linear.weight", .{prefix});
        var point_mlp: ?GS.OutputMLP = if (w.get(pmlp_key) != null)
            try GS.OutputMLP.load(gpa, w, try std.fmt.bufPrint(&buf, "{s}.point_mlp", .{prefix}), cfg.perceiver_dim, cfg.perceiver_dim)
        else
            null;
        errdefer if (point_mlp) |*pm| pm.deinit();

        const cell_width = (2.0 / @as(f32, @floatFromInt(cfg.grid_size))) * 8.0;
        var perceiver = try GS.SPointPerceiverEncoder.load(gpa, w, try std.fmt.bufPrint(&buf, "{s}.perceiver", .{prefix}), .{
            .dim_latent = cfg.perceiver_dim,
            .dim_token = cfg.dim_latent,
            .num_blocks = cfg.num_blocks,
            .num_self_attn = cfg.num_self_attn,
            .num_heads = cfg.num_heads,
            .mlp_ratio = cfg.mlp_ratio,
            .cell_width = cell_width,
            .add_kv_linear = true,
        });
        errdefer perceiver.deinit();

        const up0 = try SubdivideBlock.load(w, try std.fmt.bufPrint(&buf, "{s}.upsample.0", .{prefix}), cfg.perceiver_dim, cfg.num_groups);
        const up1 = try SubdivideBlock.load(w, try std.fmt.bufPrint(&buf, "{s}.upsample.1", .{prefix}), cfg.perceiver_dim / 4, cfg.num_groups);
        const out_layer = try V.loadLinearStr(w, try std.fmt.bufPrint(&buf, "{s}.out_layer", .{prefix}), cfg.perceiver_dim / 8);

        return .{
            .gpa = gpa,
            .cfg = cfg,
            .point_linear = point_linear,
            .point_mlp = point_mlp,
            .perceiver = perceiver,
            .upsample = .{ up0, up1 },
            .out_layer = out_layer,
        };
    }

    pub fn deinit(self: *MeshDecoderV2) void {
        if (self.point_mlp) |*pm| pm.deinit();
        self.perceiver.deinit();
        self.* = undefined;
    }

    /// Run perceiver + 2 sparse subdivide stages + output linear on `m` occupied cells.
    pub fn decodeFeatures(
        self: *const MeshDecoderV2,
        sc: *Scope,
        latent: A,
        occ_ijk: []const i32,
        occ_xyz_w: []const f32,
        m: usize,
    ) !SparseOutput {
        const out_res = self.cfg.grid_size * 4;
        if (m == 0) {
            return .{
                .coords = try self.gpa.alloc(i32, 0),
                .feats = try self.gpa.alloc(f32, 0),
                .num_voxels = 0,
                .channels = self.cfg.out_channels,
                .res = out_res,
            };
        }

        const dt = mlx.mlx_array_dtype(self.point_linear.w);
        const pos = try sc.fromF32(occ_xyz_w, &.{ @intCast(m), 3 });
        // MeshDecoder_v2 uses include_input=True in xyz_encoding.
        const pe = try V.asDtype(sc, try V.fourierEmbed(sc, pos, true, 0.0, self.cfg.pos_max_freq_log2, self.cfg.pos_num_freqs), dt);
        var query = try self.point_linear.forward(sc, pe);
        if (self.point_mlp) |pm| query = try pm.forward(sc, query);

        var h = try V.asDtype(sc, try self.perceiver.forward(sc, latent, query, occ_xyz_w, m), .float32);

        const coords0 = try self.gpa.alloc(i32, m * 4);
        defer self.gpa.free(coords0);
        for (0..m) |i| {
            coords0[i * 4 + 0] = 0;
            coords0[i * 4 + 1] = occ_ijk[i * 3 + 0];
            coords0[i * 4 + 2] = occ_ijk[i * 3 + 1];
            coords0[i * 4 + 3] = occ_ijk[i * 3 + 2];
        }

        // Stage 0: grid_size -> 2 * grid_size
        var vox1 = try subdivideAll(self.gpa, coords0);
        defer vox1.deinit(self.gpa);
        h = try self.upsample[0].forward(sc, h, try vox1.neighbors(self.gpa));
        try mlx.check(mlx.mlx_array_eval(h));
        sc.releaseExcept(&.{h});

        // Stage 1: 2 * grid_size -> 4 * grid_size
        var vox2 = try subdivideAll(self.gpa, vox1.coords);
        defer vox2.deinit(self.gpa);
        h = try self.upsample[1].forward(sc, h, try vox2.neighbors(self.gpa));
        try mlx.check(mlx.mlx_array_eval(h));
        sc.releaseExcept(&.{h});

        const n2 = vox2.len();
        const coords2 = try self.gpa.alloc(i32, n2 * 3);
        errdefer self.gpa.free(coords2);
        for (0..n2) |i| {
            coords2[i * 3 + 0] = vox2.coords[i * 4 + 1];
            coords2[i * 3 + 1] = vox2.coords[i * 4 + 2];
            coords2[i * 3 + 2] = vox2.coords[i * 4 + 3];
        }

        const out_dt = mlx.mlx_array_dtype(self.out_layer.w);
        const out_arr = try V.asDtype(sc, try self.out_layer.forward(sc, try V.asDtype(sc, h, out_dt)), .float32);
        try mlx.check(mlx.mlx_array_eval(out_arr));

        const data = mlx.mlx_array_data_float32(out_arr) orelse return error.NoData;
        const feats = try self.gpa.alloc(f32, n2 * self.cfg.out_channels);
        @memcpy(feats, data[0 .. n2 * self.cfg.out_channels]);

        return .{
            .coords = coords2,
            .feats = feats,
            .num_voxels = n2,
            .channels = self.cfg.out_channels,
            .res = out_res,
        };
    }
};

// ── Unit tests ───────────────────────────────────────────────────────────────

test "sparseGroupNorm32 matches manual fp32 group norm" {
    const gpa = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(gpa, s);
    defer sc.deinit();

    // N=2 voxels, C=4 channels, G=2 groups
    const feats = [_]f32{ 1, 2, 10, 20, 3, 4, 30, 40 };
    const w = [_]f32{ 1, 1, 2, 2 };
    const b = [_]f32{ 0, 0, 1, -1 };

    const out = try sparseGroupNorm32(
        &sc,
        try sc.fromF32(&feats, &.{ 2, 4 }),
        try sc.fromF32(&w, &.{4}),
        try sc.fromF32(&b, &.{4}),
        2,
        1e-5,
    );
    try mlx.check(mlx.mlx_array_eval(out));
    const got = mlx.mlx_array_data_float32(out) orelse return error.NoData;

    // Group 0 values: {1,2,3,4}, mean=2.5, var=1.25
    const m0: f32 = 2.5;
    const inv0: f32 = 1.0 / @sqrt(1.25 + 1e-5);
    try std.testing.expectApproxEqAbs((1.0 - m0) * inv0, got[0], 1e-4);
    try std.testing.expectApproxEqAbs((4.0 - m0) * inv0, got[5], 1e-4);
    // Group 1 values: {10,20,30,40}, mean=25, var=125
    const m1: f32 = 25.0;
    const inv1: f32 = 1.0 / @sqrt(125.0 + 1e-5);
    try std.testing.expectApproxEqAbs((10.0 - m1) * inv1 * 2.0 + 1.0, got[2], 1e-4);
    try std.testing.expectApproxEqAbs((40.0 - m1) * inv1 * 2.0 - 1.0, got[7], 1e-4);
}
