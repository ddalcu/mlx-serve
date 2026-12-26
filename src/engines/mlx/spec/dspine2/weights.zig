//! Packed DSpine2 drafter weights: the checkpoint's 244 tensors, fused the
//! way the reference's `_pack` does (gate-scaled projections, concatenated
//! gate/up MLPs, 1+norm weights, ALiBi tables, softmax layer-fusion weights).
//!
//! All derived arrays live in one arena owned by `Pack`; the raw checkpoint
//! map is released once the fused tensors are evaluated. Target vocabulary
//! tables (`emb_core`, `lm_core`) are bound later from the target model.

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const log = @import("../../../../sdk/util/log.zig");
const model_mod = @import("../../../../sdk/config/model.zig");
const config_mod = @import("config.zig");
const manifest = @import("manifest.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Weights = model_mod.Weights;
const Config = config_mod.Config;

pub const NUM_LAYERS: usize = config_mod.NUM_LAYERS;
pub const NUM_HOPS: usize = NUM_LAYERS - 1;
pub const MAX_QSP_TOP: usize = 2;

pub const GdnWeights = struct {
    mode: config_mod.GdnMode,
    target_lid: u32,
    wq: A, // [kdim, H]
    wz: A, // [vdim, H]
    conv_q: A, // f32 [kdim, 4]
    norm_w: A, // f32 [128]
    out_proj: A, // [H, vdim]
    base_scale: A, // f32 [H]
    h_down: A, // [128, H]
    s_down_w: A, // f32 [128, 32]
    s_down_b: A, // f32 [128]
    gate_up: A, // [H, 128]
    // inblock_wy only
    wkv: A = .{}, // [kdim + vdim, H]
    wa: A = .{}, // [32, H]
    wb: A = .{}, // [32, H]
    conv_kv: A = .{}, // f32 [kdim + vdim, 4]
    dt_bias: A = .{}, // f32 [32]
    a_log: A = .{}, // f32 [32]
};

pub const Layer = struct {
    qsa_lid: u32,
    in_norm: A,
    post_norm: A,
    attn_base: A, // [2, 2, H]
    attn_proj: A, // [conv_rank, H]
    mlp_base: A, // [2, 2, H]
    mlp_proj: A, // [conv_rank, H]
    wq: A, // [nh*2*hd, H]
    wk: A, // [nkv*hd, H]
    wv: A, // [nkv*hd, H]
    wo: A, // [H, nh*hd]
    q_norm_1p: A, // f32 [hd]
    k_norm_1p: A, // f32 [hd]
    q_scale_1p: A, // f32 [nh, hd]
    sink: A, // f32 [nh]
    oad_down: A, // [hd, H]
    oad_up: A, // [H, hd]
    w_gu: A, // [2I, H]
    w_down: A, // [H, I]
    gdn: ?GdnWeights,
};

pub const Hop = struct {
    read_norm: A,
    w_read_gd: A, // [768, H]
    read_up: A, // [H, 384]
    router: A, // [1024, H]
    beta: f32,
    emb_norm: A,
    state_norm: A,
    w_hn_all: A, // [3*512, H]
    w_en_all: A, // [5*512, H]
    gate_bias: A, // f32 [512]
    rec_bias: A, // f32 [512]
    write_proj: A, // [H, 512]
    write_scale: f32,
    steer_out: A, // [H, 1024]
};

pub const Pack = struct {
    a: std.mem.Allocator,
    s: S,
    cfg: Config,
    arena: std.ArrayList(A) = .empty,

    // ── entry ──
    aux_norm_w: [NUM_LAYERS]A = undefined,
    aux_down: A,
    aux_up: A,
    mtp_ew: A,
    mtp_hw: A,
    mtp_eh: A, // [H, 2H]
    si_ew: A,
    si_hw: A,
    si_down: A, // [3072, 2H]
    si_up: A, // [6, 512, H]
    si_embed: A, // [6, H]
    ctx_proj: A, // [H, 6H]
    ctx_norm_w: A,
    probs_5x6: A, // [5, 6] bf16
    w_ctx_inject: [NUM_LAYERS]A = undefined, // [H, H]
    rope_inv_freq: A, // f32 [32]

    layers: [NUM_LAYERS]Layer = undefined,
    final_norm: A,

    // ── QSP bridge ──
    core_ids: A, // i32 [8192]
    cluster_token_ids: A, // i32 [1024, 256] clamped
    cluster_is_novel: A, // bool [1024, 256]
    qsp_alibi: A, // f32 [8, 7, 7]
    tail_alibi: A, // f32 [16, 7, 7]
    hops: [NUM_HOPS]Hop = undefined,
    innov_norm: A,
    spine_norm: A,
    innov_down: A, // [384, 2560]
    innov_up: A, // [H, 384]

    // ── tail corrector ──
    tail_hn: A,
    tail_en: A,
    tail_ln: A,
    tail_gu: A, // [2*2048, 6144]
    tail_down: A, // [H, 2048]
    tail_pfx_norm: A,
    tail_qkv: A, // [3H, H]
    tail_pfx_o: A, // [H, H]

    // ── target-vocabulary derived (filled by `bindVocab`) ──
    emb_core: ?A = null, // [8192, H]
    lm_core: ?A = null, // [8192, H]

    pub fn deinit(self: *Pack) void {
        for (self.arena.items) |x| _ = mlx.mlx_array_free(x);
        self.arena.deinit(self.a);
        self.arena = .empty;
    }

    fn keep(self: *Pack, x: A) !A {
        self.arena.append(self.a, x) catch |e| {
            _ = mlx.mlx_array_free(x);
            return e;
        };
        return x;
    }

    fn res(self: *Pack, rc: c_int, o: *A) !A {
        if (rc != 0) {
            _ = mlx.mlx_array_free(o.*);
            return error.MlxError;
        }
        return self.keep(o.*);
    }

    /// Retain a raw checkpoint tensor for the lifetime of the pack.
    fn own(self: *Pack, raw: A) !A {
        var o = mlx.mlx_array_new();
        if (mlx.mlx_array_set(&o, raw) != 0) {
            _ = mlx.mlx_array_free(o);
            return error.MlxError;
        }
        return self.keep(o);
    }

    fn astype(self: *Pack, x: A, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_astype(&o, x, dt, self.s), &o);
    }

    fn add(self: *Pack, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_add(&o, x, y, self.s), &o);
    }

    fn mul(self: *Pack, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_multiply(&o, x, y, self.s), &o);
    }

    fn reshape(self: *Pack, x: A, shape: []const c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_reshape(&o, x, shape.ptr, shape.len, self.s), &o);
    }

    fn concat(self: *Pack, xs: []const A, axis: c_int) !A {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (xs) |x| _ = mlx.mlx_vector_array_append_value(vec, x);
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_concatenate_axis(&o, vec, axis, self.s), &o);
    }

    fn softmaxAxis(self: *Pack, x: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_softmax_axis(&o, x, axis, true, self.s), &o);
    }

    fn addScalar(self: *Pack, x: A, v: f32) !A {
        const c = mlx.mlx_array_new_float(v);
        defer _ = mlx.mlx_array_free(c);
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_add(&o, x, c, self.s), &o);
    }

    fn mulScalar(self: *Pack, x: A, v: f32) !A {
        const c = mlx.mlx_array_new_float(v);
        defer _ = mlx.mlx_array_free(c);
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_multiply(&o, x, c, self.s), &o);
    }

    fn sliceAxis(self: *Pack, x: A, axis: usize, start: c_int, stop: c_int) !A {
        const sh = mlx.getShape(x);
        var lo: [8]c_int = @splat(0);
        var hi: [8]c_int = undefined;
        const st: [8]c_int = @splat(1);
        @memcpy(hi[0..sh.len], sh);
        lo[axis] = start;
        hi[axis] = stop;
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_slice(&o, x, &lo, sh.len, &hi, sh.len, &st, sh.len, self.s), &o);
    }

    /// Integral clamp. Bounds must be int arrays: float scalars would promote
    /// the result to float32 (and the gathered token ids must stay int32).
    fn clipInt(self: *Pack, x: A, lo: c_int, hi: c_int) !A {
        const l = mlx.mlx_array_new_int(lo);
        defer _ = mlx.mlx_array_free(l);
        const h = mlx.mlx_array_new_int(hi);
        defer _ = mlx.mlx_array_free(h);
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_clip(&o, x, l, h, self.s), &o);
    }

    /// Rows of a target vocabulary table at `ids` (gather axis 0).
    fn take(self: *Pack, table: A, ids: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_take_axis(&o, table, ids, 0, self.s), &o);
    }
};

// ── raw checkpoint access ──

fn rawTensor(w: *const Weights, name: []const u8) !A {
    return w.get(name) orelse {
        log.err("[dspine2] missing checkpoint tensor: {s}\n", .{name});
        return error.MissingDspine2Weight;
    };
}

fn rawF32(p: *Pack, w: *const Weights, comptime fmt: []const u8, args: anytype) !A {
    var buf: [128]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const raw = try rawTensor(w, name);
    return p.astype(raw, .float32);
}

fn rawBf16(p: *Pack, w: *const Weights, comptime fmt: []const u8, args: anytype) !A {
    var buf: [128]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const raw = try rawTensor(w, name);
    if (mlx.mlx_array_dtype(raw) == .bfloat16) return p.own(raw);
    return p.astype(raw, .bfloat16);
}

fn f32HostData(raw: A) ![*]const f32 {
    if (mlx.mlx_array_dtype(raw) != .float32) return error.InvalidDspine2WeightDtype;
    try mlx.check(mlx.mlx_array_eval(raw));
    return mlx.mlx_array_data_float32(raw) orelse error.UnavailableDspine2Weight;
}

fn alibiTable(p: *Pack, nh: usize, b: usize) !A {
    // graph.zig fixes SLOTS = 7 and head counts <= 16; refuse anything larger
    // rather than overflowing this stack buffer.
    if (nh > 64 or b > 7) return error.Dspine2GeometryMismatch;
    var buf: [64 * 7 * 7]f32 = undefined;
    const denom: f64 = @floatFromInt(@max(1, nh - 1));
    var i: usize = 0;
    while (i < nh) : (i += 1) {
        const slope: f32 = @floatCast(-0.25 * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(i)) / denom));
        var r: usize = 0;
        while (r < b) : (r += 1) {
            var c: usize = 0;
            while (c < b) : (c += 1) {
                buf[i * b * b + r * b + c] = if (r > c) slope * @as(f32, @floatFromInt(r - c)) else 0;
            }
        }
    }
    const shape = [_]c_int{ @intCast(nh), @intCast(b), @intCast(b) };
    return p.keep(mlx.mlx_array_new_data(&buf, &shape, 3, .float32));
}

fn invFreq(p: *Pack, theta: f32, rotary_dim: u32) !A {
    // Match MLX's own expression bits exactly: `1.0 / (theta ** (arange(0, rd, 2, f32) / rd))`.
    // An f64 pow rounded to f32 differs from MLX's f32 `power` by 1 ULP on half the frequencies.
    var ar0 = mlx.mlx_array_new();
    const ar = try p.res(mlx.mlx_arange(&ar0, 0.0, @floatFromInt(rotary_dim), 2.0, .float32, p.s), &ar0);
    const rd = mlx.mlx_array_new_float(@floatFromInt(rotary_dim));
    defer _ = mlx.mlx_array_free(rd);
    var dv = mlx.mlx_array_new();
    const exps = try p.res(mlx.mlx_divide(&dv, ar, rd, p.s), &dv);
    const th = mlx.mlx_array_new_float(theta);
    defer _ = mlx.mlx_array_free(th);
    var pw = mlx.mlx_array_new();
    const pow = try p.res(mlx.mlx_power(&pw, th, exps, p.s), &pw);
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var iv = mlx.mlx_array_new();
    return p.res(mlx.mlx_divide(&iv, one, pow, p.s), &iv);
}

/// Validate the checkpoint manifest (all 244 tensors, shapes and dtypes).
pub fn validateCheckpoint(w: *const Weights) !void {
    for (manifest.tensors) |t| {
        const arr = w.get(t.name) orelse {
            log.err("[dspine2] checkpoint is missing tensor {s}\n", .{t.name});
            return error.MissingDspine2Weight;
        };
        const sh = mlx.getShape(arr);
        if (sh.len != t.shape.len) return reportShape(t.name, sh, t.shape);
        for (t.shape, 0..) |d, i| {
            if (@as(u32, @intCast(sh[i])) != d) return reportShape(t.name, sh, t.shape);
        }
        const want: mlx.mlx_dtype = switch (t.dtype) {
            .bf16 => .bfloat16,
            .f32 => .float32,
            .bool => .bool_,
            .i32 => .int32,
            .i64 => .int64,
        };
        if (mlx.mlx_array_dtype(arr) != want) {
            log.err("[dspine2] tensor {s} has dtype {s}, expected {s}\n", .{ t.name, @tagName(mlx.mlx_array_dtype(arr)), @tagName(want) });
            return error.Dspine2WeightDtype;
        }
    }
    if (w.map.count() != manifest.tensors.len)
        log.warn("[dspine2] checkpoint has {d} tensors; the manifest lists {d}\n", .{ w.map.count(), manifest.tensors.len });
}

fn reportShape(name: []const u8, got: []const c_int, want: []const u32) error{ Dspine2WeightShape } {
    log.err("[dspine2] tensor {s} shape {any} does not match the manifest {any}\n", .{ name, got, want });
    return error.Dspine2WeightShape;
}

/// Load and pack the checkpoint at `model_dir`. The fused arrays are evaluated
/// before this returns; the raw map is freed.
pub fn load(io: std.Io, allocator: std.mem.Allocator, s: S, model_dir: []const u8) !Pack {
    const cfg = try config_mod.parse(io, allocator, model_dir);
    manifest.validateConfig(&cfg) catch |e| {
        log.err("[dspine2] checkpoint at {s} has a geometry this build does not support: {s}\n", .{ model_dir, @errorName(e) });
        return e;
    };
    var w = try model_mod.loadWeights(io, allocator, model_dir);
    defer w.deinit();
    try validateCheckpoint(&w);

    var p = Pack{ .a = allocator, .s = s, .cfg = cfg, .aux_down = .{}, .aux_up = .{}, .mtp_ew = .{}, .mtp_hw = .{}, .mtp_eh = .{}, .si_ew = .{}, .si_hw = .{}, .si_down = .{}, .si_up = .{}, .si_embed = .{}, .ctx_proj = .{}, .ctx_norm_w = .{}, .probs_5x6 = .{}, .final_norm = .{}, .rope_inv_freq = .{}, .core_ids = .{}, .cluster_token_ids = .{}, .cluster_is_novel = .{}, .qsp_alibi = .{}, .tail_alibi = .{}, .innov_norm = .{}, .spine_norm = .{}, .innov_down = .{}, .innov_up = .{}, .tail_hn = .{}, .tail_en = .{}, .tail_ln = .{}, .tail_gu = .{}, .tail_down = .{}, .tail_pfx_norm = .{}, .tail_qkv = .{}, .tail_pfx_o = .{} };
    errdefer p.deinit();
    const H = cfg.hidden_size;
    const I = cfg.intermediate_size;
    const nh = cfg.qsa_num_heads;
    const nkv = cfg.qsa_num_kv_heads;
    const hd = cfg.qsa_head_dim;

    // ── entry ──
    for (0..NUM_LAYERS) |i| p.aux_norm_w[i] = try rawBf16(&p, &w, "aux_fusion.norms.{d}.weight", .{i});
    p.aux_down = try rawBf16(&p, &w, "aux_fusion.down.weight", .{});
    p.aux_up = try rawBf16(&p, &w, "aux_fusion.up.weight", .{});
    p.mtp_ew = try rawBf16(&p, &w, "mtp_slot0.enorm.weight", .{});
    p.mtp_hw = try rawBf16(&p, &w, "mtp_slot0.hnorm.weight", .{});
    {
        // mtp_eh = (eh_proj(f32) * gate(f32)[:, None]).astype(bf16)
        const eh = try rawF32(&p, &w, "mtp_slot0.eh_proj.weight", .{});
        const gate = try rawF32(&p, &w, "mtp_slot0.gate", .{});
        const scaled = try p.mul(eh, try p.reshape(gate, &.{ @intCast(H), 1 }));
        p.mtp_eh = try p.astype(scaled, .bfloat16);
    }
    p.si_ew = try rawBf16(&p, &w, "slot_init.enorm.weight", .{});
    p.si_hw = try rawBf16(&p, &w, "slot_init.hnorm.weight", .{});
    p.si_down = try rawBf16(&p, &w, "slot_init.down.weight", .{});
    p.si_up = try rawBf16(&p, &w, "slot_init.up", .{});
    p.si_embed = try rawBf16(&p, &w, "slot_init.slot_embed", .{});
    p.ctx_proj = try rawBf16(&p, &w, "context_proj.weight", .{});
    p.ctx_norm_w = try rawBf16(&p, &w, "context_norm.weight", .{});
    {
        const lf = try rawF32(&p, &w, "layer_fusion_weights", .{});
        p.probs_5x6 = try p.astype(try p.softmaxAxis(lf, -1), .bfloat16);
    }
    for (0..NUM_LAYERS) |i| {
        // w_ctx_inject = (ctx_inject_proj(f32) * ctx_inject_gate(f32)[:, None]).astype(bf16)
        const proj = try rawF32(&p, &w, "layers.{d}.ctx_inject_proj.weight", .{i});
        const gate = try rawF32(&p, &w, "layers.{d}.ctx_inject_gate", .{i});
        const scaled = try p.mul(proj, try p.reshape(gate, &.{ @intCast(H), 1 }));
        p.w_ctx_inject[i] = try p.astype(scaled, .bfloat16);
    }
    p.rope_inv_freq = try invFreq(&p, cfg.rope_theta, cfg.qsa_rotary_dim);

    // ── layers ──
    const gdn_k_heads: u32 = 16;
    const gdn_v_heads: u32 = 32;
    const gdn_head_dim: u32 = 128;
    for (0..NUM_LAYERS) |li| {
        var lp = Layer{
            .qsa_lid = cfg.qsa_target_layers[li],
            .in_norm = try rawBf16(&p, &w, "layers.{d}.input_layernorm.weight", .{li}),
            .post_norm = try rawBf16(&p, &w, "layers.{d}.post_attention_layernorm.weight", .{li}),
            .attn_base = try rawBf16(&p, &w, "layers.{d}.attn_conv.base_kernel", .{li}),
            .attn_proj = try rawBf16(&p, &w, "layers.{d}.attn_conv.kernel_projection.weight", .{li}),
            .mlp_base = try rawBf16(&p, &w, "layers.{d}.mlp_conv.base_kernel", .{li}),
            .mlp_proj = try rawBf16(&p, &w, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}),
            .wq = try rawBf16(&p, &w, "layers.{d}.qsa_reader.q_proj.weight", .{li}),
            .wk = try rawBf16(&p, &w, "layers.{d}.qsa_reader.k_proj.weight", .{li}),
            .wv = try rawBf16(&p, &w, "layers.{d}.qsa_reader.v_proj.weight", .{li}),
            .wo = try rawBf16(&p, &w, "layers.{d}.qsa_reader.o_proj.weight", .{li}),
            .q_norm_1p = try p.addScalar(try rawF32(&p, &w, "layers.{d}.qsa_reader.q_norm.weight", .{li}), 1.0),
            .k_norm_1p = try p.addScalar(try rawF32(&p, &w, "layers.{d}.qsa_reader.k_norm.weight", .{li}), 1.0),
            .q_scale_1p = try p.reshape(try p.addScalar(try rawF32(&p, &w, "layers.{d}.qsa_reader.q_scale", .{li}), 1.0), &.{ @intCast(nh), @intCast(hd) }),
            .sink = try rawF32(&p, &w, "layers.{d}.qsa_reader.sink_logits", .{li}),
            .oad_down = try rawBf16(&p, &w, "layers.{d}.qsa_reader.o_adapt_down.weight", .{li}),
            .oad_up = try rawBf16(&p, &w, "layers.{d}.qsa_reader.o_adapt_up.weight", .{li}),
            .w_gu = try p.concat(&.{ try rawBf16(&p, &w, "layers.{d}.mlp.gate_proj.weight", .{li}), try rawBf16(&p, &w, "layers.{d}.mlp.up_proj.weight", .{li}) }, 0),
            .w_down = try rawBf16(&p, &w, "layers.{d}.mlp.down_proj.weight", .{li}),
            .gdn = null,
        };
        const mode = cfg.gdn_modes[li];
        if (cfg.gdn_layer_map[li]) |glid| {
            if (mode != .none) {
                const gp = struct {
                    fn n(buf: *[128]u8, l: usize, suf: []const u8) ![]const u8 {
                        return std.fmt.bufPrint(buf, "layers.{d}.gdn_reader.{s}", .{ l, suf });
                    }
                };
                _ = gp;
                var g = GdnWeights{
                    .mode = mode,
                    .target_lid = glid,
                    .wq = try rawBf16(&p, &w, "layers.{d}.gdn_reader.q_proj.weight", .{li}),
                    .wz = try rawBf16(&p, &w, "layers.{d}.gdn_reader.in_proj_z.weight", .{li}),
                    .conv_q = try rawF32(&p, &w, "layers.{d}.gdn_reader.conv_q_weight", .{li}),
                    .norm_w = try rawF32(&p, &w, "layers.{d}.gdn_reader.norm.weight", .{li}),
                    .out_proj = try rawBf16(&p, &w, "layers.{d}.gdn_reader.out_proj.weight", .{li}),
                    .base_scale = try rawF32(&p, &w, "layers.{d}.clsm_gate.base_scale", .{li}),
                    .h_down = try rawBf16(&p, &w, "layers.{d}.clsm_gate.h_down.weight", .{li}),
                    .s_down_w = try rawF32(&p, &w, "layers.{d}.clsm_gate.s_down.weight", .{li}),
                    .s_down_b = try rawF32(&p, &w, "layers.{d}.clsm_gate.s_down.bias", .{li}),
                    .gate_up = try rawBf16(&p, &w, "layers.{d}.clsm_gate.gate_up.weight", .{li}),
                };
                if (mode == .inblock_wy) {
                    g.wkv = try rawBf16(&p, &w, "layers.{d}.gdn_reader.kv_proj.weight", .{li});
                    g.wa = try rawBf16(&p, &w, "layers.{d}.gdn_reader.in_proj_a.weight", .{li});
                    g.wb = try rawBf16(&p, &w, "layers.{d}.gdn_reader.in_proj_b.weight", .{li});
                    g.conv_kv = try rawF32(&p, &w, "layers.{d}.gdn_reader.conv_kv_weight", .{li});
                    g.dt_bias = try rawF32(&p, &w, "layers.{d}.gdn_reader.dt_bias", .{li});
                    g.a_log = try rawF32(&p, &w, "layers.{d}.gdn_reader.A_log", .{li});
                }
                _ = gdn_k_heads;
                _ = gdn_v_heads;
                _ = gdn_head_dim;
                lp.gdn = g;
            }
        }
        p.layers[li] = lp;
    }
    p.final_norm = try rawBf16(&p, &w, "norm.weight", .{});

    // ── QSP bridge ──
    p.core_ids = try p.astype(try rawTensor(&w, "bridge.core_ids"), .int32);
    {
        const cti = try rawTensor(&w, "bridge.cluster_token_ids");
        p.cluster_token_ids = try p.clipInt(try p.astype(cti, .int32), 0, @intCast(cfg.vocab_size - 1));
    }
    p.cluster_is_novel = try p.own(try rawTensor(&w, "bridge.cluster_is_novel"));
    p.qsp_alibi = try alibiTable(&p, cfg.qsp_num_heads, cfg.num_proposals);
    p.tail_alibi = try alibiTable(&p, cfg.tail_num_heads, cfg.num_proposals);
    {
        var sig_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig_arr);
        try mlx.check(mlx.mlx_sigmoid(&sig_arr, try rawTensor(&w, "bridge.raw_inv_temp"), p.s));
        const sig_inv = try f32HostData(sig_arr); // MLX's own f32 sigmoid, as in the reference
        const write_scales = try f32HostData(try rawTensor(&w, "bridge.write_scales"));
        const steer_scales = try f32HostData(try rawTensor(&w, "bridge.steer_scales"));
        const pfx_q = try rawBf16(&p, &w, "bridge.pfx_q.weight", .{});
        const gate_q = try rawBf16(&p, &w, "bridge.gate_q.weight", .{});
        const pfx_k = try rawBf16(&p, &w, "bridge.pfx_k.weight", .{});
        const pfx_v = try rawBf16(&p, &w, "bridge.pfx_v.weight", .{});
        const adj_v = try rawBf16(&p, &w, "bridge.adj_v.weight", .{});
        const gate_e = try rawBf16(&p, &w, "bridge.gate_e.weight", .{});
        const gate_biases = try rawF32(&p, &w, "bridge.gate_biases", .{});
        const rec_biases = try rawF32(&p, &w, "bridge.rec_gate_biases", .{});
        for (0..NUM_HOPS) |hop| {
            const steer_scale = steer_scales[hop];
            const steer_out_f32 = try rawF32(&p, &w, "bridge.steer_out_projs.{d}.weight", .{hop});
            const steer_out_scaled = try p.mulScalar(steer_out_f32, steer_scale);
            p.hops[hop] = .{
                .read_norm = try rawBf16(&p, &w, "bridge.read_norms.{d}.weight", .{hop}),
                .w_read_gd = try p.concat(&.{ try rawBf16(&p, &w, "bridge.read_gate.{d}.weight", .{hop}), try rawBf16(&p, &w, "bridge.read_down.{d}.weight", .{hop}) }, 0),
                .read_up = blk: {
                    const ru = try rawF32(&p, &w, "bridge.read_up.{d}.weight", .{hop});
                    const rs = try f32HostData(try rawTensor(&w, "bridge.read_res_scales"));
                    break :blk try p.astype(try p.mulScalar(ru, rs[hop]), .bfloat16);
                },
                .router = try rawBf16(&p, &w, "bridge.cluster_routers.{d}.weight", .{hop}),
                .beta = 0.5 + 11.5 * sig_inv[hop],
                .emb_norm = try rawBf16(&p, &w, "bridge.emb_norms.{d}.weight", .{hop}),
                .state_norm = try rawBf16(&p, &w, "bridge.state_norms.{d}.weight", .{hop}),
                .w_hn_all = try p.concat(&.{ pfx_q, gate_q, try rawBf16(&p, &w, "bridge.ctx_mods.{d}.weight", .{hop}) }, 0),
                .w_en_all = try p.concat(&.{ pfx_k, pfx_v, adj_v, gate_e, try rawBf16(&p, &w, "bridge.steer_e_projs.{d}.weight", .{hop}) }, 0),
                .gate_bias = try p.reshape(try p.sliceAxis(gate_biases, 0, @intCast(hop), @intCast(hop + 1)), &.{512}),
                .rec_bias = try p.reshape(try p.sliceAxis(rec_biases, 0, @intCast(if (hop == 0) 0 else hop - 1), @intCast(if (hop == 0) 1 else hop)), &.{512}),
                .write_proj = try rawBf16(&p, &w, "bridge.write_projs.{d}.weight", .{hop}),
                .write_scale = write_scales[hop],
                .steer_out = try p.astype(steer_out_scaled, .bfloat16),
            };
        }
    }
    p.innov_norm = try rawBf16(&p, &w, "bridge.innov_norm.weight", .{});
    p.spine_norm = try rawBf16(&p, &w, "bridge.spine_norm.weight", .{});
    p.innov_down = try rawBf16(&p, &w, "bridge.innov_down.weight", .{});
    p.innov_up = try rawBf16(&p, &w, "bridge.innov_up.weight", .{});

    // ── tail corrector ──
    p.tail_hn = try rawBf16(&p, &w, "tail_corrector.h_norm.weight", .{});
    p.tail_en = try rawBf16(&p, &w, "tail_corrector.embed_norm.weight", .{});
    p.tail_ln = try rawBf16(&p, &w, "tail_corrector.lm_norm.weight", .{});
    p.tail_gu = try p.concat(&.{ try rawBf16(&p, &w, "tail_corrector.gate_proj.weight", .{}), try rawBf16(&p, &w, "tail_corrector.up_proj.weight", .{}) }, 0);
    p.tail_down = try rawBf16(&p, &w, "tail_corrector.down_proj.weight", .{});
    p.tail_pfx_norm = try rawBf16(&p, &w, "tail_corrector.pfx_norm.weight", .{});
    p.tail_qkv = try p.concat(&.{ try rawBf16(&p, &w, "tail_corrector.pfx_q.weight", .{}), try rawBf16(&p, &w, "tail_corrector.pfx_k.weight", .{}), try rawBf16(&p, &w, "tail_corrector.pfx_v.weight", .{}) }, 0);
    p.tail_pfx_o = try rawBf16(&p, &w, "tail_corrector.pfx_o.weight", .{});

    // Evaluate everything once so the raw checkpoint buffers can be freed.
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (p.arena.items) |x| _ = mlx.mlx_vector_array_append_value(vec, x);
        try mlx.check(mlx.mlx_eval(vec));
    }
    log.info("[dspine2] packed {d} tensors ({d} derived/owned arrays, bf16 draft, hidden={d})\n", .{ manifest.tensors.len, p.arena.items.len, H });
    _ = I;
    _ = nkv;
    return p;
}

/// Gather the shortlist rows of the target's embedding and LM-head tables
/// (`emb_core`, `lm_core`, [8192, H] bf16) from full tables. Called by the
/// runner once the target's vocab tables are known.
pub fn setCoreTables(p: *Pack, emb_core: A, lm_core: A) !void {
    if (p.emb_core != null and p.lm_core != null) return;
    p.emb_core = try p.own(emb_core);
    p.lm_core = try p.own(lm_core);
}

test "dspine2 weights: packs the shipped checkpoint when it is on disk" {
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
    var p = try load(std.testing.io, allocator, s, dir);
    defer p.deinit();
    try std.testing.expect(mlx.mlx_array_dtype(p.mtp_eh) == .bfloat16);
    try std.testing.expect(mlx.mlx_array_dtype(p.tail_qkv) == .bfloat16);
    try std.testing.expectEqual(@as(c_int, 6144), mlx.getShape(p.tail_qkv)[0]);
    try std.testing.expectEqual(@as(c_int, 4096), mlx.getShape(p.tail_gu)[0]);
    try std.testing.expectEqual(@as(c_int, 5), mlx.getShape(p.probs_5x6)[0]);
    try std.testing.expect(mlx.mlx_array_dtype(p.cluster_token_ids) == .int32);
    try std.testing.expect(mlx.mlx_array_dtype(p.core_ids) == .int32);
    try std.testing.expectEqual(@as(c_int, 1024), mlx.getShape(p.cluster_token_ids)[0]);
    try std.testing.expectEqual(@as(c_int, 256), mlx.getShape(p.cluster_token_ids)[1]);
    try std.testing.expect(p.layers[2].gdn != null);
    try std.testing.expect(p.layers[2].gdn.?.mode == .readonly);
    try std.testing.expect(p.layers[3].gdn.?.mode == .inblock_wy);
    try std.testing.expect(p.layers[4].gdn.?.mode == .inblock_wy);
    try std.testing.expect(p.emb_core == null);
}
