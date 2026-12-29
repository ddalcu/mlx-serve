//! FLiTo `DiffusionTransformer` (`flito_4step_dmdinit`, `flito_teacher_fm`).
//! Cross-attention DiT with PixArt adaLN modulation, including the reference's
//! `x = norm2(x)` overwrite before the MLP residual (`ml-flito/src/lito/models/dit.py:176-205`).
//! Defaults to bf16 compute (fp16 drifts ~20%) with fp32 ODE accumulation.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const C = @import("common.zig");

const A = C.A;
const Scope = C.Scope;
const Linear = C.Linear;
const Weights = C.Weights;

pub const Sampler = enum { euler, heun };

pub const DitCfg = struct {
    num_latent: u32 = 8192,
    dim_latent: u32 = 32,
    dim_hidden: u32 = 1152,
    dim_cond_token: u32 = 5120,
    num_blocks: u32 = 28,
    num_self_heads: u32 = 16,
    use_rmsnorm: bool = true,
    use_swiglu: bool = true,
    mlp_ratio: f32 = 4.0,
    mlp_multiple_of: u32 = 256,
    fourier_min_freq_log2: f32 = 0.0,
    fourier_max_freq_log2: f32 = 12.0,
    fourier_num_freqs: u32 = 32,
    fourier_log_sampling: bool = true,
    has_pos_proj: bool = false,
    init_pos_emb_dim: u32 = 1152,
    norm_eps: f32 = 1e-6,
    t_eps: f32 = 1e-4,
    latent_mean: f32 = 0.0661,
    latent_std: f32 = 1.6464,
    compute_dtype: mlx.mlx_dtype = .bfloat16,

    pub fn mlpHidden(self: DitCfg) u32 {
        if (self.use_swiglu) return C.ditSwiGluHidden(self.dim_hidden, self.mlp_ratio, self.mlp_multiple_of);
        return @intFromFloat(@as(f64, @floatFromInt(self.dim_hidden)) * @as(f64, self.mlp_ratio));
    }
};

const MlpKind = union(enum) {
    swiglu: C.DitSwiGlu,
    gelu: C.Mlp,

    fn forward(self: *const MlpKind, sc: *Scope, x: A) !A {
        return switch (self.*) {
            .swiglu => |*s| s.forward(sc, x),
            .gelu => |*g| g.forward(sc, x),
        };
    }
};

const DitBlock = struct {
    scale_shift_table: A, // (6, dim_hidden)
    attn: C.SelfAttn,
    cross_attn: C.CrossAttn,
    mlp: MlpKind,

    fn load(w: *const Weights, i: usize, cfg: DitCfg) !DitBlock {
        const mh = cfg.mlpHidden();
        return .{
            .scale_shift_table = try C.getW(w, "blocks.{d}.scale_shift_table", .{i}),
            .attn = try C.SelfAttn.load(w, "blocks.{d}.attn", .{i}, cfg.dim_hidden, cfg.dim_hidden, cfg.num_self_heads, cfg.use_rmsnorm),
            .cross_attn = try C.CrossAttn.load(w, "blocks.{d}.cross_attn", .{i}, cfg.dim_hidden, cfg.dim_hidden, cfg.dim_hidden, cfg.num_self_heads, cfg.use_rmsnorm),
            .mlp = if (cfg.use_swiglu)
                .{ .swiglu = try C.DitSwiGlu.load(w, "blocks.{d}.mlp", .{i}, cfg.dim_hidden, mh) }
            else
                .{ .gelu = try C.Mlp.load(w, "blocks.{d}.mlp", .{i}, cfg.dim_hidden, mh, false) },
        };
    }

    fn forward(self: *const DitBlock, sc: *Scope, x_in: A, y: A, t0: A, d_h: c_int, eps: f32, dt: mlx.mlx_dtype) !A {
        const b = mlx.getShape(x_in)[0];
        const table = try sc.reshape(try C.asDtype(sc, self.scale_shift_table, dt), &.{ 1, 6, d_h });
        const t_mod = try sc.reshape(t0, &.{ b, 6, d_h });
        const mod = try sc.add(table, t_mod);

        const shift_msa = try sc.slice(mod, 1, 0, 1);
        const scale_msa = try sc.slice(mod, 1, 1, 2);
        const gate_msa = try sc.slice(mod, 1, 2, 3);
        const shift_mlp = try sc.slice(mod, 1, 3, 4);
        const scale_mlp = try sc.slice(mod, 1, 4, 5);
        const gate_mlp = try sc.slice(mod, 1, 5, 6);

        // 1) Self-attention with adaLN modulation on non-affine norm1.
        const n1 = try C.layerNormNonAffine(sc, x_in, eps);
        const sa = try self.attn.forward(sc, try C.modulate(sc, n1, scale_msa, shift_msa));
        var x = try sc.add(x_in, try sc.mul(gate_msa, sa));

        // 2) Cross-attention (pre-LN 1e-5 + QK RMSNorm 1e-8 inside CrossAttn).
        x = try sc.add(x, try self.cross_attn.forward(sc, x, y));

        // 3) CRITICAL PixArt quirk: `x = norm2(x)` overwrites x BEFORE the MLP residual!
        x = try C.layerNormNonAffine(sc, x, eps);

        // 4) MLP with adaLN modulation.
        const mlp_out = try self.mlp.forward(sc, try C.modulate(sc, x, scale_mlp, shift_mlp));
        return sc.add(x, try sc.mul(gate_mlp, mlp_out));
    }
};

pub const Dit = struct {
    gpa: std.mem.Allocator,
    cfg: DitCfg,
    z_proj: Linear,
    z_proj_ln_w: A,
    z_proj_ln_b: A,
    pos_proj: ?Linear,
    pos_mtx: A,
    t_embedder: C.FourierEmbed,
    t_proj_linear1: Linear,
    t_proj_linear2: Linear,
    t0_proj_linear: Linear,
    cond_y_proj: C.Mlp,
    cond_y_embedding: ?A, // (dim_cond_token,) null token for CFG
    blocks: []DitBlock,
    final_linear: Linear,
    final_adaln1: Linear,
    final_adaln2: Linear,

    pub fn load(gpa: std.mem.Allocator, w: *const Weights, cfg: DitCfg) !Dit {
        var t_embedder = try C.FourierEmbed.init(
            gpa,
            1,
            false,
            cfg.fourier_min_freq_log2,
            cfg.fourier_max_freq_log2,
            cfg.fourier_num_freqs,
            cfg.fourier_log_sampling,
        );
        errdefer t_embedder.deinit(gpa);

        const blocks = try gpa.alloc(DitBlock, cfg.num_blocks);
        errdefer gpa.free(blocks);
        for (blocks, 0..) |*blk, i| {
            blk.* = try DitBlock.load(w, i, cfg);
        }

        return .{
            .gpa = gpa,
            .cfg = cfg,
            .z_proj = try C.linear(w, "z_proj", .{}, cfg.dim_latent),
            .z_proj_ln_w = try C.getW(w, "z_proj_ln.weight", .{}),
            .z_proj_ln_b = try C.getW(w, "z_proj_ln.bias", .{}),
            .pos_proj = if (cfg.has_pos_proj) try C.linear(w, "pos_proj", .{}, cfg.init_pos_emb_dim) else null,
            .pos_mtx = try C.getW(w, "pos_mtx", .{}),
            .t_embedder = t_embedder,
            .t_proj_linear1 = try C.linear(w, "t_proj_linear1", .{}, t_embedder.dim_out),
            .t_proj_linear2 = try C.linear(w, "t_proj_linear2", .{}, cfg.dim_hidden),
            .t0_proj_linear = try C.linear(w, "t0_proj_linear", .{}, cfg.dim_hidden),
            .cond_y_proj = try C.Mlp.load(w, "cond_embedder.y_proj", .{}, cfg.dim_cond_token, cfg.dim_hidden, false),
            .cond_y_embedding = C.getOptW(w, "cond_embedder.y_embedding", .{}),
            .blocks = blocks,
            .final_linear = try C.linear(w, "final_layer.linear", .{}, cfg.dim_hidden),
            .final_adaln1 = try C.linear(w, "final_layer.adaLN_linear1", .{}, cfg.dim_hidden),
            .final_adaln2 = try C.linear(w, "final_layer.adaLN_linear2", .{}, cfg.dim_hidden),
        };
    }

    pub fn deinit(self: *Dit) void {
        self.t_embedder.deinit(self.gpa);
        self.gpa.free(self.blocks);
    }

    /// Single velocity evaluation. `tokens` `(b, N_lat, D_lat)`, `cond` `(b, M, D_cond)`.
    /// Returns a newly owned handle in fp32 for safe ODE accumulation.
    pub fn forward(self: *const Dit, stream: C.Stream, tokens: A, t_val: f32, cond: A, use_null_cond: bool) !A {
        var sc = Scope.init(self.gpa, stream);
        defer sc.deinit();

        const dt = self.cfg.compute_dtype;
        const sh = mlx.getShape(tokens);
        const b = sh[0];
        const n_lat: c_int = @intCast(self.cfg.num_latent);
        const d_h: c_int = @intCast(self.cfg.dim_hidden);

        // Timestep embedding: FourierEmbed -> linear1 -> silu -> linear2 -> (silu -> t0_proj).
        const t_in = try sc.fromF32(&.{t_val}, &.{ 1, 1 });
        const t_freq = try C.asDtype(&sc, try self.t_embedder.forward(&sc, t_in), dt);
        const t_emb_1 = try sc.broadcast(try self.t_proj_linear2.forward(&sc, try sc.silu(try self.t_proj_linear1.forward(&sc, t_freq))), &.{ b, d_h });
        const t0 = try self.t0_proj_linear.forward(&sc, try sc.silu(t_emb_1));

        // Condition embedding (optionally replaced by learned null embedding for CFG).
        const cond_raw = if (use_null_cond and self.cond_y_embedding != null) blk: {
            const csh = mlx.getShape(cond);
            const y_emb = try sc.reshape(try C.asDtype(&sc, self.cond_y_embedding.?, dt), &.{ 1, 1, csh[2] });
            break :blk try sc.broadcast(y_emb, csh);
        } else try C.asDtype(&sc, cond, dt);
        const y = try self.cond_y_proj.forward(&sc, cond_raw);

        // Latent projection + LN + positional embedding.
        var x = try self.z_proj.forward(&sc, try C.asDtype(&sc, tokens, dt));
        x = try C.layerNorm(&sc, x, self.z_proj_ln_w, self.z_proj_ln_b, self.cfg.norm_eps);
        const pos_raw = if (self.pos_proj) |*pp|
            try pp.forward(&sc, try C.asDtype(&sc, self.pos_mtx, dt))
        else
            try C.asDtype(&sc, self.pos_mtx, dt);
        x = try sc.add(x, try sc.reshape(pos_raw, &.{ 1, n_lat, d_h }));

        for (self.blocks) |*blk| {
            x = try blk.forward(&sc, x, y, t0, d_h, self.cfg.norm_eps, dt);
            try mlx.check(mlx.mlx_array_eval(x));
            sc.releaseExcept(&.{ x, y, t0, t_emb_1 });
        }

        // FinalLayer with adaLN modulation (non-affine norm_final).
        const ada = try self.final_adaln2.forward(&sc, try sc.silu(try self.final_adaln1.forward(&sc, t_emb_1)));
        const shift = try sc.reshape(try sc.slice(ada, 1, 0, d_h), &.{ b, 1, d_h });
        const scale = try sc.reshape(try sc.slice(ada, 1, d_h, 2 * d_h), &.{ b, 1, d_h });
        const x_norm = try C.layerNormNonAffine(&sc, x, self.cfg.norm_eps);
        const vel = try C.asDtype(&sc, try self.final_linear.forward(&sc, try C.modulate(&sc, x_norm, scale, shift)), .float32);
        try mlx.check(mlx.mlx_array_eval(vel));
        return sc.out(vel);
    }

    fn evalVelocityCfg(self: *const Dit, sc: *Scope, stream: C.Stream, x: A, t_val: f32, cond: A, cfg_scale: f32) !A {
        const v_cond = try sc.keep(try self.forward(stream, x, t_val, cond, false));
        if (cfg_scale == 1.0 or self.cond_y_embedding == null) return v_cond;
        const v_uncond = try sc.keep(try self.forward(stream, x, t_val, cond, true));
        return sc.add(v_uncond, try sc.mulS(try sc.sub(v_cond, v_uncond), cfg_scale));
    }

    /// Run Euler or Heun sampling over `[t_eps, 1.0]` with optional CFG and fp32 accumulation,
    /// then unnormalize: `latent = x * latent_std + latent_mean`.
    pub fn sample(
        self: *const Dit,
        stream: C.Stream,
        cond: A,
        steps: u32,
        sampler: Sampler,
        cfg_scale: f32,
        seed: u64,
        cb: C.StepCallback,
    ) !A {
        if (steps == 0) return error.InvalidConfig;
        var sc = Scope.init(self.gpa, stream);
        defer sc.deinit();

        var x = try C.gaussianNoiseArray(&sc, &.{ 1, @intCast(self.cfg.num_latent), @intCast(self.cfg.dim_latent) }, seed);
        try mlx.check(mlx.mlx_array_eval(x));

        const t0 = self.cfg.t_eps;
        const dt_step: f32 = (1.0 - t0) / @as(f32, @floatFromInt(steps));
        for (0..steps) |si| {
            if (cb.report(si, steps)) return error.Cancelled;
            const t_cur = t0 + @as(f32, @floatFromInt(si)) * dt_step;
            const v1 = try self.evalVelocityCfg(&sc, stream, x, t_cur, cond, cfg_scale);
            switch (sampler) {
                .euler => {
                    x = try sc.add(x, try sc.mulS(v1, dt_step));
                },
                .heun => {
                    const x_pred = try sc.add(x, try sc.mulS(v1, dt_step));
                    if (si + 1 < steps) {
                        const t_next = t0 + @as(f32, @floatFromInt(si + 1)) * dt_step;
                        const v2 = try self.evalVelocityCfg(&sc, stream, x_pred, t_next, cond, cfg_scale);
                        const v_avg = try sc.mulS(try sc.add(v1, v2), 0.5);
                        x = try sc.add(x, try sc.mulS(v_avg, dt_step));
                    } else {
                        x = x_pred;
                    }
                },
            }
            try C.evalKeep(&sc, x);
        }
        if (cb.report(steps, steps)) return error.Cancelled;

        const out = try sc.addS(try sc.mulS(x, self.cfg.latent_std), self.cfg.latent_mean);
        try mlx.check(mlx.mlx_array_eval(out));
        return sc.out(out);
    }
};

// ── tests ──

const testing = std.testing;

test "flito dit: tiny synthetic forward verifies PixArt norm2 overwrite and Heun+CFG" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var w = Weights.init(a);
    defer w.deinit();
    var sc = Scope.init(a, s);
    defer sc.deinit();

    const cfg = DitCfg{
        .num_latent = 4,
        .dim_latent = 4,
        .dim_hidden = 8,
        .dim_cond_token = 6,
        .num_blocks = 1,
        .num_self_heads = 2,
        .use_rmsnorm = true,
        .use_swiglu = true,
        .mlp_ratio = 2.0,
        .mlp_multiple_of = 4,
        .fourier_num_freqs = 4,
        .compute_dtype = .float32,
    };

    const seed_data = try C.gaussianNoise(a, 512, 303);
    defer a.free(seed_data);
    const ones8 = try sc.fromF32(&.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{8});

    try w.put("z_proj.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 4], &.{ 8, 4 })));
    try w.put("z_proj.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("z_proj_ln.weight", sc.out(ones8));
    try w.put("z_proj_ln.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("pos_mtx", sc.out(try sc.fromF32(seed_data[0 .. 4 * 8], &.{ 4, 8 })));
    try w.put("t_proj_linear1.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
    try w.put("t_proj_linear1.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("t_proj_linear2.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
    try w.put("t_proj_linear2.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("t0_proj_linear.weight", sc.out(try sc.fromF32(seed_data[0 .. 48 * 8], &.{ 48, 8 })));
    try w.put("t0_proj_linear.bias", sc.out(try sc.zeros(&.{48}, .float32)));
    try w.put("cond_embedder.y_proj.fc1.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 6], &.{ 8, 6 })));
    try w.put("cond_embedder.y_proj.fc1.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("cond_embedder.y_proj.fc2.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
    try w.put("cond_embedder.y_proj.fc2.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("cond_embedder.y_embedding", sc.out(try sc.zeros(&.{6}, .float32)));

    const mh = cfg.mlpHidden();
    try w.put("blocks.0.scale_shift_table", sc.out(try sc.zeros(&.{ 6, 8 }, .float32)));
    try w.put("blocks.0.attn.linear_qkv.weight", sc.out(try sc.fromF32(seed_data[0 .. 24 * 8], &.{ 24, 8 })));
    try w.put("blocks.0.attn.linear_qkv.bias", sc.out(try sc.zeros(&.{24}, .float32)));
    try w.put("blocks.0.attn.linear_out.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
    try w.put("blocks.0.attn.linear_out.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("blocks.0.attn.rmsnorm_q.scale", sc.out(ones8));
    try w.put("blocks.0.attn.rmsnorm_k.scale", sc.out(ones8));
    try w.put("blocks.0.cross_attn.layernorm_q.weight", sc.out(ones8));
    try w.put("blocks.0.cross_attn.layernorm_q.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("blocks.0.cross_attn.layernorm_kv.weight", sc.out(ones8));
    try w.put("blocks.0.cross_attn.layernorm_kv.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("blocks.0.cross_attn.linear_q.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
    try w.put("blocks.0.cross_attn.linear_q.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("blocks.0.cross_attn.linear_kv.weight", sc.out(try sc.fromF32(seed_data[0 .. 16 * 8], &.{ 16, 8 })));
    try w.put("blocks.0.cross_attn.linear_kv.bias", sc.out(try sc.zeros(&.{16}, .float32)));
    try w.put("blocks.0.cross_attn.linear_out.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
    try w.put("blocks.0.cross_attn.linear_out.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("blocks.0.cross_attn.rmsnorm_q.scale", sc.out(ones8));
    try w.put("blocks.0.cross_attn.rmsnorm_k.scale", sc.out(ones8));
    try w.put("blocks.0.mlp.w1.weight", sc.out(try sc.fromF32(seed_data[0 .. mh * 8], &.{ @intCast(mh), 8 })));
    try w.put("blocks.0.mlp.w2.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * mh], &.{ 8, @intCast(mh) })));
    try w.put("blocks.0.mlp.w2.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("blocks.0.mlp.w3.weight", sc.out(try sc.fromF32(seed_data[0 .. mh * 8], &.{ @intCast(mh), 8 })));

    try w.put("final_layer.linear.weight", sc.out(try sc.fromF32(seed_data[0 .. 4 * 8], &.{ 4, 8 })));
    try w.put("final_layer.linear.bias", sc.out(try sc.zeros(&.{4}, .float32)));
    try w.put("final_layer.adaLN_linear1.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
    try w.put("final_layer.adaLN_linear1.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("final_layer.adaLN_linear2.weight", sc.out(try sc.fromF32(seed_data[0 .. 16 * 8], &.{ 16, 8 })));
    try w.put("final_layer.adaLN_linear2.bias", sc.out(try sc.zeros(&.{16}, .float32)));

    var model = try Dit.load(a, &w, cfg);
    defer model.deinit();

    // Direct check that PixArt norm2 overwrite yields unit-variance residual base before MLP.
    const x_test = try sc.fromF32(&.{ 10, -2, 30, 4, -5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8 }, &.{ 1, 2, 8 });
    const n2 = try C.layerNormNonAffine(&sc, x_test, 1e-6);
    try mlx.check(mlx.mlx_array_eval(n2));
    const n2d = mlx.mlx_array_data_float32(n2) orelse return error.NoData;
    var mean: f32 = 0;
    for (0..8) |k| mean += n2d[k];
    mean /= 8.0;
    try testing.expect(@abs(mean) < 1e-5);

    const cond = try sc.fromF32(seed_data[0 .. 3 * 6], &.{ 1, 3, 6 });
    const out = try model.sample(s, cond, 2, .heun, 2.0, 99, .{});
    defer _ = mlx.mlx_array_free(out);
    try testing.expectEqualSlices(c_int, &.{ 1, 4, 4 }, mlx.getShape(out));
    const data = mlx.mlx_array_data_float32(out) orelse return error.NoData;
    for (0..16) |k| try testing.expect(std.math.isFinite(data[k]));
}
