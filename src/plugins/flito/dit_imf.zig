//! FLiTo `MultiHeadFullSelfDiffusionTransformer` (`flito_1step`, `flito_4step_mfinit`).
//! Full self-attention over `concat([latents, cond, time])`, fp16 compute with fp32
//! RMSNorm and fp32 ODE Euler accumulation, plus latent unnormalization.
//! Mirrors `ml-flito/src/lito/mlx/models/dit_imf.py`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const C = @import("common.zig");

const A = C.A;
const Scope = C.Scope;
const Linear = C.Linear;
const Weights = C.Weights;

pub const DitImfCfg = struct {
    num_latent: u32 = 8192,
    dim_latent: u32 = 32,
    dim_hidden: u32 = 1536,
    dim_cond_token: u32 = 5120,
    num_shared_blocks: u32 = 30,
    num_self_heads: u32 = 24,
    mlp_ratio: f32 = 3.0,
    mlp_multiple_of: u32 = 256,
    freq_dim: u32 = 256,
    max_period: f32 = 10000.0,
    num_time_start_tokens: u32 = 32,
    num_time_end_tokens: u32 = 32,
    num_time_delta_tokens: u32 = 32,
    norm_eps: f32 = 1e-6,
    latent_mean: f32 = 0.0661,
    latent_std: f32 = 1.6464,
    compute_dtype: mlx.mlx_dtype = .float16,

    pub fn mlpHidden(self: DitImfCfg) u32 {
        return C.ditSwiGluHidden(self.dim_hidden, self.mlp_ratio, self.mlp_multiple_of);
    }

    pub fn totalTimeTokens(self: DitImfCfg) u32 {
        return self.num_time_start_tokens + self.num_time_end_tokens + self.num_time_delta_tokens;
    }
};

const FullSelfBlock = struct {
    norm1_scale: A,
    norm2_scale: A,
    attn: C.SelfAttn,
    attn_scale: A,
    mlp_scale: A,
    mlp: C.DitSwiGlu,

    fn load(w: *const Weights, i: usize, cfg: DitImfCfg) !FullSelfBlock {
        return .{
            .norm1_scale = try C.getW(w, "shared_blocks.{d}.norm1.scale", .{i}),
            .norm2_scale = try C.getW(w, "shared_blocks.{d}.norm2.scale", .{i}),
            .attn = try C.SelfAttn.load(w, "shared_blocks.{d}.attn", .{i}, cfg.dim_hidden, cfg.dim_hidden, cfg.num_self_heads, true),
            .attn_scale = try C.getW(w, "shared_blocks.{d}.attn_scale", .{i}),
            .mlp_scale = try C.getW(w, "shared_blocks.{d}.mlp_scale", .{i}),
            .mlp = try C.DitSwiGlu.load(w, "shared_blocks.{d}.mlp", .{i}, cfg.dim_hidden, cfg.mlpHidden()),
        };
    }

    fn forward(self: *const FullSelfBlock, sc: *Scope, x: A, eps: f32, dt: mlx.mlx_dtype) !A {
        const n1 = try C.rmsNormFp32(sc, x, self.norm1_scale, eps);
        const a = try self.attn.forward(sc, n1);
        const x1 = try sc.add(x, try sc.mul(a, try C.asDtype(sc, self.attn_scale, dt)));

        const n2 = try C.rmsNormFp32(sc, x1, self.norm2_scale, eps);
        const m = try self.mlp.forward(sc, n2);
        return sc.add(x1, try sc.mul(m, try C.asDtype(sc, self.mlp_scale, dt)));
    }
};

pub const DitImf = struct {
    gpa: std.mem.Allocator,
    cfg: DitImfCfg,
    z_proj: Linear,
    pos_mtx: A,
    cond_pos_mtx: A,
    cond_y_proj: C.Mlp,
    time_start_emb: C.SinusoidalEmbedder,
    time_end_emb: C.SinusoidalEmbedder,
    time_delta_emb: C.SinusoidalEmbedder,
    shared_blocks: []FullSelfBlock,
    final_norm_scale: A,
    final_linear: Linear,

    pub fn load(gpa: std.mem.Allocator, w: *const Weights, cfg: DitImfCfg) !DitImf {
        const blocks = try gpa.alloc(FullSelfBlock, cfg.num_shared_blocks);
        errdefer gpa.free(blocks);
        for (blocks, 0..) |*blk, i| {
            blk.* = try FullSelfBlock.load(w, i, cfg);
        }
        return .{
            .gpa = gpa,
            .cfg = cfg,
            .z_proj = try C.linear(w, "z_proj", .{}, cfg.dim_latent),
            .pos_mtx = try C.getW(w, "pos_mtx", .{}),
            .cond_pos_mtx = try C.getW(w, "cond_pos_mtx", .{}),
            .cond_y_proj = try C.Mlp.load(w, "cond_embedder.y_proj", .{}, cfg.dim_cond_token, cfg.dim_hidden, false),
            .time_start_emb = try C.SinusoidalEmbedder.load(w, "time_embedder_dict.time_start", .{}, cfg.dim_hidden, cfg.freq_dim, cfg.max_period),
            .time_end_emb = try C.SinusoidalEmbedder.load(w, "time_embedder_dict.time_end", .{}, cfg.dim_hidden, cfg.freq_dim, cfg.max_period),
            .time_delta_emb = try C.SinusoidalEmbedder.load(w, "time_embedder_dict.time_delta", .{}, cfg.dim_hidden, cfg.freq_dim, cfg.max_period),
            .shared_blocks = blocks,
            .final_norm_scale = try C.getW(w, "modality_final_layers.0.norm.scale", .{}),
            .final_linear = try C.linear(w, "modality_final_layers.0.linear", .{}, cfg.dim_hidden),
        };
    }

    pub fn deinit(self: *DitImf) void {
        self.gpa.free(self.shared_blocks);
    }

    /// Single velocity evaluation. `tokens` `(1, N_lat, D_lat)`, `cond` `(1, M, D_cond)`.
    /// Returns a newly owned handle in `fp32` for safe ODE accumulation.
    pub fn forward(self: *const DitImf, stream: C.Stream, tokens: A, t_start: f32, t_end: f32, cond: A) !A {
        var sc = Scope.init(self.gpa, stream);
        defer sc.deinit();

        const dt = self.cfg.compute_dtype;
        const b: c_int = 1;
        const n_lat: c_int = @intCast(self.cfg.num_latent);
        const d_h: c_int = @intCast(self.cfg.dim_hidden);

        const ts_arr = try sc.fromF32(&.{t_start}, &.{1});
        const te_arr = try sc.fromF32(&.{t_end}, &.{1});
        const td_arr = try sc.fromF32(&.{t_end - t_start}, &.{1});

        const e_s = try sc.broadcast(try sc.reshape(try C.asDtype(&sc, try self.time_start_emb.forward(&sc, ts_arr), dt), &.{ b, 1, d_h }), &.{ b, @intCast(self.cfg.num_time_start_tokens), d_h });
        const e_e = try sc.broadcast(try sc.reshape(try C.asDtype(&sc, try self.time_end_emb.forward(&sc, te_arr), dt), &.{ b, 1, d_h }), &.{ b, @intCast(self.cfg.num_time_end_tokens), d_h });
        const e_d = try sc.broadcast(try sc.reshape(try C.asDtype(&sc, try self.time_delta_emb.forward(&sc, td_arr), dt), &.{ b, 1, d_h }), &.{ b, @intCast(self.cfg.num_time_delta_tokens), d_h });

        const time_toks = try sc.add(
            try sc.concat(&.{ e_s, e_e, e_d }, 1),
            try sc.reshape(try C.asDtype(&sc, self.cond_pos_mtx, dt), &.{ 1, @intCast(self.cfg.totalTimeTokens()), d_h }),
        );

        const cond_h = try self.cond_y_proj.forward(&sc, try C.asDtype(&sc, cond, dt));
        const lat_in = try C.asDtype(&sc, tokens, dt);
        const lat_h = try sc.add(
            try self.z_proj.forward(&sc, lat_in),
            try sc.reshape(try C.asDtype(&sc, self.pos_mtx, dt), &.{ 1, n_lat, d_h }),
        );

        var x = try sc.concat(&.{ lat_h, cond_h, time_toks }, 1);
        for (self.shared_blocks) |*blk| {
            x = try blk.forward(&sc, x, self.cfg.norm_eps, dt);
            try C.evalKeep(&sc, x);
        }

        const lat_out = try sc.slice(x, 1, 0, n_lat);
        const normed = try C.rmsNormFp32(&sc, lat_out, self.final_norm_scale, self.cfg.norm_eps);
        const vel = try C.asDtype(&sc, try self.final_linear.forward(&sc, normed), .float32);
        try mlx.check(mlx.mlx_array_eval(vel));
        return sc.out(vel);
    }

    /// Run Euler sampling over `steps` uniform intervals in `[0, 1]` with fp32 accumulation,
    /// then unnormalize: `latent = x * latent_std + latent_mean`.
    pub fn sample(
        self: *const DitImf,
        stream: C.Stream,
        cond: A,
        steps: u32,
        seed: u64,
        cb: C.StepCallback,
    ) !A {
        if (steps == 0) return error.InvalidConfig;
        var sc = Scope.init(self.gpa, stream);
        defer sc.deinit();

        var x = try C.gaussianNoiseArray(&sc, &.{ 1, @intCast(self.cfg.num_latent), @intCast(self.cfg.dim_latent) }, seed);
        try mlx.check(mlx.mlx_array_eval(x));

        const step_f: f32 = 1.0 / @as(f32, @floatFromInt(steps));
        for (0..steps) |si| {
            if (cb.report(si, steps)) return error.Cancelled;
            const t_start: f32 = @as(f32, @floatFromInt(si)) * step_f;
            const t_end: f32 = @as(f32, @floatFromInt(si + 1)) * step_f;
            const v_raw = try self.forward(stream, x, t_start, t_end, cond);
            const v = try sc.keep(v_raw);
            x = try sc.add(x, try sc.mulS(v, step_f));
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

test "flito dit_imf: tiny synthetic 1-step sample shape, finiteness, and cancel" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var w = Weights.init(a);
    defer w.deinit();
    var sc = Scope.init(a, s);
    defer sc.deinit();

    const cfg = DitImfCfg{
        .num_latent = 4,
        .dim_latent = 4,
        .dim_hidden = 8,
        .dim_cond_token = 6,
        .num_shared_blocks = 1,
        .num_self_heads = 2,
        .mlp_ratio = 2.0,
        .mlp_multiple_of = 4,
        .freq_dim = 4,
        .num_time_start_tokens = 2,
        .num_time_end_tokens = 2,
        .num_time_delta_tokens = 2,
        .compute_dtype = .float32,
    };

    const seed_data = try C.gaussianNoise(a, 512, 202);
    defer a.free(seed_data);
    const ones8 = try sc.fromF32(&.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{8});

    try w.put("z_proj.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 4], &.{ 8, 4 })));
    try w.put("z_proj.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("pos_mtx", sc.out(try sc.fromF32(seed_data[0 .. 4 * 8], &.{ 4, 8 })));
    try w.put("cond_pos_mtx", sc.out(try sc.fromF32(seed_data[0 .. 6 * 8], &.{ 6, 8 })));
    try w.put("cond_embedder.y_proj.fc1.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 6], &.{ 8, 6 })));
    try w.put("cond_embedder.y_proj.fc1.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("cond_embedder.y_proj.fc2.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
    try w.put("cond_embedder.y_proj.fc2.bias", sc.out(try sc.zeros(&.{8}, .float32)));

    inline for (.{ "time_start", "time_end", "time_delta" }) |name| {
        try w.put("time_embedder_dict." ++ name ++ ".mlp_linear1.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 4], &.{ 8, 4 })));
        try w.put("time_embedder_dict." ++ name ++ ".mlp_linear1.bias", sc.out(try sc.zeros(&.{8}, .float32)));
        try w.put("time_embedder_dict." ++ name ++ ".mlp_linear2.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
        try w.put("time_embedder_dict." ++ name ++ ".mlp_linear2.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    }

    const mh = cfg.mlpHidden();
    try w.put("shared_blocks.0.norm1.scale", sc.out(ones8));
    try w.put("shared_blocks.0.norm2.scale", sc.out(ones8));
    try w.put("shared_blocks.0.attn.linear_qkv.weight", sc.out(try sc.fromF32(seed_data[0 .. 24 * 8], &.{ 24, 8 })));
    try w.put("shared_blocks.0.attn.linear_qkv.bias", sc.out(try sc.zeros(&.{24}, .float32)));
    try w.put("shared_blocks.0.attn.linear_out.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * 8], &.{ 8, 8 })));
    try w.put("shared_blocks.0.attn.linear_out.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("shared_blocks.0.attn.rmsnorm_q.scale", sc.out(ones8));
    try w.put("shared_blocks.0.attn.rmsnorm_k.scale", sc.out(ones8));
    try w.put("shared_blocks.0.attn_scale", sc.out(ones8));
    try w.put("shared_blocks.0.mlp_scale", sc.out(ones8));
    try w.put("shared_blocks.0.mlp.w1.weight", sc.out(try sc.fromF32(seed_data[0 .. mh * 8], &.{ @intCast(mh), 8 })));
    try w.put("shared_blocks.0.mlp.w2.weight", sc.out(try sc.fromF32(seed_data[0 .. 8 * mh], &.{ 8, @intCast(mh) })));
    try w.put("shared_blocks.0.mlp.w2.bias", sc.out(try sc.zeros(&.{8}, .float32)));
    try w.put("shared_blocks.0.mlp.w3.weight", sc.out(try sc.fromF32(seed_data[0 .. mh * 8], &.{ @intCast(mh), 8 })));

    try w.put("modality_final_layers.0.norm.scale", sc.out(ones8));
    try w.put("modality_final_layers.0.linear.weight", sc.out(try sc.fromF32(seed_data[0 .. 4 * 8], &.{ 4, 8 })));
    try w.put("modality_final_layers.0.linear.bias", sc.out(try sc.zeros(&.{4}, .float32)));

    var model = try DitImf.load(a, &w, cfg);
    defer model.deinit();

    const cond = try sc.fromF32(seed_data[0 .. 3 * 6], &.{ 1, 3, 6 });
    const out = try model.sample(s, cond, 1, 7, .{});
    defer _ = mlx.mlx_array_free(out);
    try testing.expectEqualSlices(c_int, &.{ 1, 4, 4 }, mlx.getShape(out));
    const data = mlx.mlx_array_data_float32(out) orelse return error.NoData;
    for (0..16) |k| try testing.expect(std.math.isFinite(data[k]));

    // Cancel check: immediately abort on step 0.
    const Canceller = struct {
        fn stop(_: ?*anyopaque, _: usize, _: usize) bool {
            return true;
        }
    };
    try testing.expectError(error.Cancelled, model.sample(s, cond, 2, 7, .{ .onStep = Canceller.stop }));
}
