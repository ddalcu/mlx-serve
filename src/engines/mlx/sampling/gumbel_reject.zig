//! Single-kernel GPU Gumbel-Max Leviathan rejection sampling for speculative decoding.
//! Reads `[1+m, V]` verify logits + optional `[m, V]` draft logits and returns `[1+m, 2]` u32
//! (`accept_flag, tok_id`), avoiding `[1+m, V]` softmax/residual materialization.
const std = @import("std");
const kernels = @import("../../../mlx/kernels.zig");
const kernelSource = kernels.source;
const mlx = @import("../../../mlx/ffi.zig");
const SamplingParams = @import("params.zig").SamplingParams;

pub const HEADER = kernelSource("kernels/sampling/gumbel_reject_header.metal");
/// The 1024-thread kernels (`SOURCE`, `FINAL_SOURCE`) take `HEADER_1024`: M1/M2 would otherwise compile a pipeline
/// capped below 1024 on register pressure and fail the launch at eval.
pub const HEADER_1024 = HEADER ++ kernels.tg1024_header;
pub const SOURCE = kernelSource("kernels/sampling/gumbel_reject.metal") ++ kernels.tg1024_tail;
pub const TYPICAL_SOURCE = kernelSource("kernels/sampling/typical_verify.metal") ++ kernels.tg1024_tail;
pub const MAX_SOURCE = kernelSource("kernels/sampling/gumbel_1row_max.metal");
pub const HIST_SOURCE = kernelSource("kernels/sampling/gumbel_1row_hist.metal");
pub const GATHER_SOURCE = kernelSource("kernels/sampling/gumbel_1row_gather.metal");
pub const FINAL_SOURCE = kernelSource("kernels/sampling/gumbel_1row_final.metal") ++ kernels.tg1024_tail;

const FAST_NG: c_int = 64;
const FAST_MIN_V: c_int = 8192;
var max_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hist_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gather_kernel: ?mlx.mlx_fast_metal_kernel = null;
var final_kernel: ?mlx.mlx_fast_metal_kernel = null;
const FastCfgKey = struct { vocab: c_int, dtype: mlx.mlx_dtype };
const FastCfgs = struct {
    max: mlx.mlx_fast_metal_kernel_config,
    hist: mlx.mlx_fast_metal_kernel_config,
    gather: mlx.mlx_fast_metal_kernel_config,
    final: mlx.mlx_fast_metal_kernel_config,
};
var fast_cfg_cache: std.AutoHashMapUnmanaged(FastCfgKey, FastCfgs) = .{};

fn fastConfigs(key: FastCfgKey) !FastCfgs {
    if (fast_cfg_cache.get(key)) |c| return c;
    const c_max = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_max);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_max, &[_]c_int{FAST_NG}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_max, FAST_NG * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_max, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_max, "T", key.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_max, "V", key.vocab));

    const c_hist = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_hist);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_hist, &[_]c_int{1}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_hist, &[_]c_int{FAST_NG * 32}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_hist, &[_]c_int{FAST_NG}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_hist, &[_]c_int{FAST_NG}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_hist, FAST_NG * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_hist, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_hist, "T", key.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_hist, "V", key.vocab));

    const c_gather = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_gather);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_gather, &[_]c_int{3}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_gather, &[_]c_int{TG}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_gather, &[_]c_int{TG}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_gather, &[_]c_int{TG}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_gather, &[_]c_int{FAST_NG}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_gather, FAST_NG * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_gather, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_gather, "T", key.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_gather, "V", key.vocab));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_gather, "CAP", TG));

    const c_final = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_final);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_final, &[_]c_int{1}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_final, TG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_final, TG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_final, "T", key.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_final, "V", key.vocab));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_final, "TG", TG));

    const cfgs: FastCfgs = .{ .max = c_max, .hist = c_hist, .gather = c_gather, .final = c_final };
    try fast_cfg_cache.put(std.heap.c_allocator, key, cfgs);
    return cfgs;
}
const FastKernels = struct {
    max: mlx.mlx_fast_metal_kernel,
    hist: mlx.mlx_fast_metal_kernel,
    gather: mlx.mlx_fast_metal_kernel,
    final: mlx.mlx_fast_metal_kernel,
};

fn makeKernel(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const in_n = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_n);
    const out_n = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_n);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_n, out_n, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

fn fastKernels() !FastKernels {
    return .{
        .max = try makeKernel(&max_kernel, "msv_gumbel_1row_max", &.{"logits"}, &.{"block_max"}, MAX_SOURCE, HEADER),
        .hist = try makeKernel(&hist_kernel, "msv_gumbel_1row_hist", &.{ "logits", "block_max", "fparams", "uparams", "keys" }, &.{ "row_m", "tg_hist", "tg_best_v", "tg_best_i" }, HIST_SOURCE, HEADER),
        .gather = try makeKernel(&gather_kernel, "msv_gumbel_1row_gather", &.{ "logits", "row_m", "tg_hist", "fparams", "uparams" }, &.{ "meta", "cand_k", "cand_e", "cand_i", "tg_rest" }, GATHER_SOURCE, HEADER),
        .final = try makeKernel(&final_kernel, "msv_gumbel_1row_final", &.{ "logits", "row_m", "meta", "cand_k", "cand_e", "cand_i", "tg_rest", "tg_best_v", "tg_best_i", "fparams", "uparams", "keys" }, &.{"tok"}, FINAL_SOURCE, HEADER_1024),
    };
}

pub const MAX_ROWS: usize = 16;
const TG: c_int = 1024;

var kernel: ?mlx.mlx_fast_metal_kernel = null;
var typical_kernel: ?mlx.mlx_fast_metal_kernel = null;
const CfgKey = struct { rows: c_int, vocab: c_int, dtype: mlx.mlx_dtype };
var cfg_cache: std.AutoHashMapUnmanaged(CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var typical_cfg_cache: std.AutoHashMapUnmanaged(CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn typicalConfig(key: CfgKey) !mlx.mlx_fast_metal_kernel_config {
    if (typical_cfg_cache.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const corr_shape = [_]c_int{key.rows};
    const m_shape = [_]c_int{key.rows - 1};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &corr_shape, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &m_shape, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &m_shape, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, TG * key.rows, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, TG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "V", key.vocab));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TG", TG));
    try typical_cfg_cache.put(std.heap.c_allocator, key, c);
    return c;
}

pub const TypicalVerifyOut = struct {
    corr_samples: mlx.mlx_array,
    accept_p: mlx.mlx_array,
    accept_floor: mlx.mlx_array,

    pub fn deinit(self: *TypicalVerifyOut) void {
        _ = mlx.mlx_array_free(self.corr_samples);
        _ = mlx.mlx_array_free(self.accept_p);
        _ = mlx.mlx_array_free(self.accept_floor);
    }
};

/// Single-kernel GPU typical-acceptance verifier over `v_logits` `[1+m, V]` and lazy `draft_ids_1d` `[m]`.
/// Eliminates `[1+m, V]` f32 softmax/filter/entropy materialization while keeping inline `suppress_mask`.
pub fn typicalVerify(
    v_logits: mlx.mlx_array,
    draft_ids_1d: mlx.mlx_array,
    m: u32,
    sp: SamplingParams,
    delta: f32,
    eps: f32,
    keys: []const [2]u32,
    s: mlx.mlx_stream,
) !TypicalVerifyOut {
    return typicalVerifyImpl(v_logits, draft_ids_1d, m, sp, delta, eps, keys, false, s);
}

/// Single-kernel GPU exact point-mass verifier over `v_logits` `[1+m, V]`: draws one masked/filtered
/// Gumbel-Max token per row (`[1+m]` int32) for point-mass exact MTP and prompt-lookup rounds.
pub fn exactPointMassVerify(
    v_logits: mlx.mlx_array,
    m: u32,
    sp: SamplingParams,
    keys: []const [2]u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m == 0 or 1 + @as(usize, m) > MAX_ROWS) return error.InvalidShape;
    const zeros: [MAX_ROWS]i32 = @splat(0);
    const dummy = mlx.mlx_array_new_data(&zeros, &[_]c_int{@intCast(m)}, 1, .int32);
    defer _ = mlx.mlx_array_free(dummy);
    const out = try typicalVerifyImpl(v_logits, dummy, m, sp, 0.0, 1.0, keys, true, s);
    _ = mlx.mlx_array_free(out.accept_p);
    _ = mlx.mlx_array_free(out.accept_floor);
    return out.corr_samples;
}

fn typicalVerifyImpl(
    v_logits: mlx.mlx_array,
    draft_ids_1d: mlx.mlx_array,
    m: u32,
    sp: SamplingParams,
    delta: f32,
    eps: f32,
    keys: []const [2]u32,
    skip_typical: bool,
    s: mlx.mlx_stream,
) !TypicalVerifyOut {
    const sh = mlx.getShape(v_logits);
    if (sh.len < 2 or m == 0) return error.InvalidShape;
    const vocab = sh[sh.len - 1];
    const rows: c_int = @intCast(1 + m);
    if (vocab <= 0 or rows < 2 or @as(usize, @intCast(rows)) > MAX_ROWS or keys.len != @as(usize, @intCast(rows))) return error.InvalidShape;
    if (mlx.mlx_array_size(v_logits) != @as(usize, @intCast(rows)) * @as(usize, @intCast(vocab))) return error.InvalidShape;
    if (mlx.mlx_array_size(draft_ids_1d) != m) return error.InvalidShape;

    var v_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_flat);
    try mlx.check(mlx.mlx_reshape(&v_flat, v_logits, &[_]c_int{ rows, vocab }, 2, s));
    const dtype = mlx.mlx_array_dtype(v_flat);

    var d_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d_i32);
    try mlx.check(mlx.mlx_astype(&d_i32, draft_ids_1d, .int32, s));
    var d_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d_flat);
    try mlx.check(mlx.mlx_reshape(&d_flat, d_i32, &[_]c_int{@intCast(m)}, 1, s));

    var mask_owned: mlx.mlx_array = .{ .ctx = null };
    defer if (mask_owned.ctx != null) {
        _ = mlx.mlx_array_free(mask_owned);
    };
    var has_mask: u32 = 0;
    const mask_in: mlx.mlx_array = if (sp.suppress_mask) |sm| blk: {
        if (mlx.mlx_array_dtype(sm) != .bool_ or mlx.mlx_array_size(sm) != @as(usize, @intCast(vocab))) return error.InvalidShape;
        mask_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&mask_owned, sm, &[_]c_int{vocab}, 1, s));
        has_mask = 1;
        break :blk mask_owned;
    } else blk: {
        const dummy = [_]bool{false};
        mask_owned = mlx.mlx_array_new_data(&dummy, &[_]c_int{1}, 1, .bool_);
        break :blk mask_owned;
    };

    const inv_t: f32 = 1.0 / @max(sp.temperature, 1e-6);
    const min_p = sp.min_p orelse 0.0;
    const do_m: u32 = if (min_p > 0.0) 1 else 0;
    const lmp: f32 = if (do_m != 0) @log(@max(min_p, 1e-38)) else -std.math.inf(f32);
    const flags: u32 = has_mask | (if (skip_typical) @as(u32, 2) else 0);

    const fparams_v = [_]f32{ inv_t, sp.top_p, lmp, delta, eps };
    const fparams = mlx.mlx_array_new_data(&fparams_v, &[_]c_int{5}, 1, .float32);
    defer _ = mlx.mlx_array_free(fparams);

    const uparams_v = [_]u32{ sp.top_k, do_m, flags, m };
    const uparams = mlx.mlx_array_new_data(&uparams_v, &[_]c_int{4}, 1, .uint32);
    defer _ = mlx.mlx_array_free(uparams);

    const key_arr = mlx.mlx_array_new_data(@ptrCast(keys.ptr), &[_]c_int{rows * 2}, 1, .uint32);
    defer _ = mlx.mlx_array_free(key_arr);

    const k = try makeKernel(
        &typical_kernel,
        "msv_typical_verify",
        &.{ "v_logits", "draft_ids", "mask", "fparams", "uparams", "keys" },
        &.{ "corr", "accept_p", "accept_floor" },
        TYPICAL_SOURCE,
        HEADER_1024,
    );
    const inputs = [_]mlx.mlx_array{ v_flat, d_flat, mask_in, fparams, uparams, key_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, in_vec, try typicalConfig(.{ .rows = rows, .vocab = vocab, .dtype = dtype }), s));

    var corr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(corr);
    try mlx.check(mlx.mlx_vector_array_get(&corr, outs, 0));
    var accept_p = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(accept_p);
    try mlx.check(mlx.mlx_vector_array_get(&accept_p, outs, 1));
    var accept_floor = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(accept_floor);
    try mlx.check(mlx.mlx_vector_array_get(&accept_floor, outs, 2));
    return .{ .corr_samples = corr, .accept_p = accept_p, .accept_floor = accept_floor };
}

fn config(key: CfgKey) !mlx.mlx_fast_metal_kernel_config {
    if (cfg_cache.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const out_shape = [_]c_int{ key.rows, 2 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, TG * key.rows, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, TG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "V", key.vocab));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TG", TG));
    try cfg_cache.put(std.heap.c_allocator, key, c);
    return c;
}

/// Runs single-kernel GPU Gumbel-Max Leviathan rejection over `v_logits` `[rows, V]`.
/// `d_logits`: optional `[draft_q_rows, V]` draft logits (when null, `v_logits` is passed as a dummy
/// and `draft_q_rows` must be 0 so all draft rows use point-mass acceptance).
/// Returns `[rows, 2]` uint32 (`accept_flag, tok_id`), lazy on stream `s`.
pub fn reject(
    v_logits: mlx.mlx_array,
    d_logits: ?mlx.mlx_array,
    draft_ids: []const u32,
    draft_q_rows: u32,
    sp: SamplingParams,
    keys: []const [6]u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const sh = mlx.getShape(v_logits);
    if (sh.len < 2) return error.InvalidShape;
    const vocab = sh[sh.len - 1];
    const rows: c_int = @intCast(draft_ids.len);
    if (rows <= 0 or draft_ids.len > MAX_ROWS or keys.len != draft_ids.len) return error.InvalidShape;

    var v_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_flat);
    try mlx.check(mlx.mlx_reshape(&v_flat, v_logits, &[_]c_int{ rows, vocab }, 2, s));

    const dtype = mlx.mlx_array_dtype(v_flat);
    const d_in = d_logits orelse v_flat;

    const inv_t: f32 = 1.0 / @max(sp.temperature, 1e-6);
    const min_p = sp.min_p orelse 0.0;
    const do_m: u32 = if (min_p > 0.0) 1 else 0;
    const lmp: f32 = if (do_m != 0) @log(@max(min_p, 1e-38)) else -std.math.inf(f32);

    const fparams_v = [_]f32{ inv_t, sp.top_p, lmp };
    const fparams = mlx.mlx_array_new_data(&fparams_v, &[_]c_int{3}, 1, .float32);
    defer _ = mlx.mlx_array_free(fparams);

    const uparams_v = [_]u32{ sp.top_k, do_m, draft_q_rows, @intCast(rows) };
    const uparams = mlx.mlx_array_new_data(&uparams_v, &[_]c_int{4}, 1, .uint32);
    defer _ = mlx.mlx_array_free(uparams);

    const dids = mlx.mlx_array_new_data(draft_ids.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(dids);

    const key_arr = mlx.mlx_array_new_data(@ptrCast(keys.ptr), &[_]c_int{rows * 6}, 1, .uint32);
    defer _ = mlx.mlx_array_free(key_arr);

    if (kernel == null) {
        const names_in = [_][*:0]const u8{ "v_logits", "d_logits", "draft_ids", "fparams", "uparams", "keys" };
        const names_out = [_][*:0]const u8{"out"};
        const in_n = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
        defer _ = mlx.mlx_vector_string_free(in_n);
        const out_n = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
        defer _ = mlx.mlx_vector_string_free(out_n);
        const k = mlx.mlx_fast_metal_kernel_new("msv_gumbel_reject", in_n, out_n, SOURCE, HEADER_1024, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        kernel = k;
    }

    const inputs = [_]mlx.mlx_array{ v_flat, d_in, dids, fparams, uparams, key_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kernel.?, in_vec, try config(.{ .rows = rows, .vocab = vocab, .dtype = dtype }), s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// 1-row GPU Gumbel-Max sample for `logits` `[1, V]`, returning `[1]` uint32 (lazy).
/// Uses the 64-TG split for `V >= FAST_MIN_V` and 1-TG fallback for smaller vocabs.
pub fn sample1Row(logits: mlx.mlx_array, sp: SamplingParams, k0: u32, k1: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(logits);
    if (sh.len >= 2 and sh[sh.len - 1] >= FAST_MIN_V) return sample1Row64(logits, sp, k0, k1, s);
    return sample1RowSingleTg(logits, sp, k0, k1, s);
}

fn sample1RowSingleTg(logits: mlx.mlx_array, sp: SamplingParams, k0: u32, k1: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const draft_ids = [_]u32{0};
    const keys = [_][6]u32{.{ 0, 0, 0, 0, k0, k1 }};
    const out = try reject(logits, null, &draft_ids, 0, sp, &keys, s);
    defer _ = mlx.mlx_array_free(out);
    var tok2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok2d);
    try mlx.check(mlx.mlx_slice(&tok2d, out, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 1, 2 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var tok = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&tok, tok2d, &[_]c_int{1}, 1, s));
    return tok;
}

/// 64-TG 1-row GPU Gumbel-Max sample for `logits` `[1, V]` (`V >= FAST_MIN_V`), returning `[1]` uint32 (lazy).
pub fn sample1Row64(logits: mlx.mlx_array, sp: SamplingParams, k0: u32, k1: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(logits);
    if (sh.len < 2) return error.InvalidShape;
    const vocab = sh[sh.len - 1];
    if (vocab < FAST_MIN_V) return sample1RowSingleTg(logits, sp, k0, k1, s);

    var v_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_flat);
    try mlx.check(mlx.mlx_reshape(&v_flat, logits, &[_]c_int{vocab}, 1, s));
    const dtype = mlx.mlx_array_dtype(v_flat);

    const inv_t: f32 = 1.0 / @max(sp.temperature, 1e-6);
    const min_p = sp.min_p orelse 0.0;
    const do_m: u32 = if (min_p > 0.0) 1 else 0;
    const lmp: f32 = if (do_m != 0) @log(@max(min_p, 1e-38)) else -std.math.inf(f32);

    const fparams_v = [_]f32{ inv_t, sp.top_p, lmp };
    const fparams = mlx.mlx_array_new_data(&fparams_v, &[_]c_int{3}, 1, .float32);
    defer _ = mlx.mlx_array_free(fparams);
    const uparams_v = [_]u32{ sp.top_k, do_m };
    const uparams = mlx.mlx_array_new_data(&uparams_v, &[_]c_int{2}, 1, .uint32);
    defer _ = mlx.mlx_array_free(uparams);
    const keys_v = [_]u32{ k0, k1 };
    const key_arr = mlx.mlx_array_new_data(&keys_v, &[_]c_int{2}, 1, .uint32);
    defer _ = mlx.mlx_array_free(key_arr);

    const fk = try fastKernels();
    const cfgs = try fastConfigs(.{ .vocab = vocab, .dtype = dtype });

    var block_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block_max);
    {
        const ins = [_]mlx.mlx_array{v_flat};
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, fk.max, iv, cfgs.max, s));
        try mlx.check(mlx.mlx_vector_array_get(&block_max, ov, 0));
    }
    var row_m = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row_m);
    var tg_hist = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tg_hist);
    var tg_best_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tg_best_v);
    var tg_best_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tg_best_i);
    {
        const ins = [_]mlx.mlx_array{ v_flat, block_max, fparams, uparams, key_arr };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, fk.hist, iv, cfgs.hist, s));
        try mlx.check(mlx.mlx_vector_array_get(&row_m, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&tg_hist, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&tg_best_v, ov, 2));
        try mlx.check(mlx.mlx_vector_array_get(&tg_best_i, ov, 3));
    }
    var meta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(meta);
    var cand_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_k);
    var cand_e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_e);
    var cand_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_i);
    var tg_rest = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tg_rest);
    {
        const ins = [_]mlx.mlx_array{ v_flat, row_m, tg_hist, fparams, uparams };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, fk.gather, iv, cfgs.gather, s));
        try mlx.check(mlx.mlx_vector_array_get(&meta, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&cand_k, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&cand_e, ov, 2));
        try mlx.check(mlx.mlx_vector_array_get(&cand_i, ov, 3));
        try mlx.check(mlx.mlx_vector_array_get(&tg_rest, ov, 4));
    }
    {
        const ins = [_]mlx.mlx_array{ v_flat, row_m, meta, cand_k, cand_e, cand_i, tg_rest, tg_best_v, tg_best_i, fparams, uparams, key_arr };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, fk.final, iv, cfgs.final, s));
        var tok = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&tok, ov, 0));
        return tok;
    }
}

// ── Host reference for differential testing ──

fn mix32(h_in: u32) u32 {
    var h = h_in;
    h ^= h >> 16;
    h *%= 0x7FEB352D;
    h ^= h >> 15;
    h *%= 0x846CA68B;
    h ^= h >> 16;
    return h;
}

fn drawGumbel(id: u32, k0: u32, k1: u32) f32 {
    const h = mix32(mix32(id *% 0x9E3779B1 +% k0) +% k1);
    const u: f32 = (@as(f32, @floatFromInt(h >> 9)) + 0.5) * 1.1920928955078125e-7;
    return -@log(-@log(u));
}

fn drawUnif(k0: u32, k1: u32) f32 {
    const h = mix32(mix32(k0) +% k1);
    return (@as(f32, @floatFromInt(h >> 9)) + 0.5) * 1.1920928955078125e-7;
}

fn drawVal(raw: f32, inv_t: f32) f32 {
    if (std.math.isNan(raw)) return -std.math.inf(f32);
    if (std.math.isInf(raw) and raw > 0) return std.math.floatMax(f32);
    const x = raw * inv_t;
    if (x == 0.0) return 0.0;
    const max_fin: f32 = @bitCast(@as(u32, 0x7f7f_fffe));
    return @min(x, max_fin);
}

pub const RowVerdict = struct { accept: u32, tok: u32 };

/// Exact CPU reference for one row of `msv_gumbel_reject` (point-mass or bonus row).
pub fn cpuReferencePointMass(
    allocator: std.mem.Allocator,
    logits: []const f32,
    d_id: u32,
    is_point_mass: bool,
    sp: SamplingParams,
    bk0: u32,
    bk1: u32,
) !RowVerdict {
    const V = logits.len;
    const inv_t: f32 = 1.0 / @max(sp.temperature, 1e-6);
    const min_p = sp.min_p orelse 0.0;
    const lmp: f32 = if (min_p > 0.0) @log(@max(min_p, 1e-38)) else -std.math.inf(f32);

    const Item = struct { v: f32, id: u32 };
    const items = try allocator.alloc(Item, V);
    defer allocator.free(items);
    var m: f32 = -std.math.inf(f32);
    for (logits, 0..) |x, i| {
        const v = drawVal(x, inv_t);
        items[i] = .{ .v = v, .id = @intCast(i) };
        if (v > m) m = v;
    }
    if (!(m > -std.math.inf(f32))) {
        return .{ .accept = if (is_point_mass and d_id == 0) 1 else 0, .tok = 0 };
    }
    std.mem.sort(Item, items, {}, struct {
        fn lt(_: void, a: Item, b: Item) bool {
            if (a.v != b.v) return a.v > b.v;
            return a.id < b.id;
        }
    }.lt);

    const k_lim: usize = if (sp.top_k > 0 and sp.top_k < V) sp.top_k else V;
    var z_k: f64 = 0;
    for (items[0..k_lim]) |it| {
        if (it.v > -std.math.inf(f32)) z_k += @exp(@as(f64, it.v - m));
    }
    const p_lim: f64 = @as(f64, @max(sp.top_p, 1.17549435e-38)) * z_k;

    var above: f64 = 0;
    var best_s: f32 = -std.math.inf(f32);
    var best_id: u32 = items[0].id;
    for (items[0..k_lim], 0..) |it, rank| {
        if (!(it.v > -std.math.inf(f32))) break;
        const keep = (rank == 0) or ((sp.top_p >= 1.0 or above < p_lim) and (min_p <= 0.0 or it.v - m >= lmp));
        if (keep) {
            const s = (it.v - m) + drawGumbel(it.id, bk0, bk1);
            if (s > best_s or (s == best_s and it.id < best_id)) {
                best_s = s;
                best_id = it.id;
            }
        }
        above += @exp(@as(f64, it.v - m));
    }
    return .{ .accept = if (is_point_mass and best_id == d_id) 1 else 0, .tok = best_id };
}

pub const TypicalRowRef = struct { tok: u32, accept_p: f32, accept_floor: f32 };

/// Exact float64 host reference for one row of `msv_typical_verify`.
pub fn cpuReferenceTypicalVerify(
    allocator: std.mem.Allocator,
    logits: []const f32,
    mask_opt: ?[]const bool,
    d_id: u32,
    is_draft: bool,
    sp: SamplingParams,
    delta: f32,
    eps: f32,
    bk0: u32,
    bk1: u32,
) !TypicalRowRef {
    const V = logits.len;
    const inv_t: f32 = 1.0 / @max(sp.temperature, 1e-6);
    const min_p = sp.min_p orelse 0.0;
    const lmp: f32 = if (min_p > 0.0) @log(@max(min_p, 1e-38)) else -std.math.inf(f32);

    const Item = struct { v: f32, id: u32 };
    const items = try allocator.alloc(Item, V);
    defer allocator.free(items);
    var m: f32 = -std.math.inf(f32);
    for (logits, 0..) |x, i| {
        const masked = if (mask_opt) |mk| mk[i] else false;
        const v = if (masked) -std.math.inf(f32) else drawVal(x, inv_t);
        items[i] = .{ .v = v, .id = @intCast(i) };
        if (v > m) m = v;
    }
    if (!(m > -std.math.inf(f32))) {
        const ok0 = is_draft and d_id == 0 and !(if (mask_opt) |mk| mk[0] else false);
        return .{ .tok = 0, .accept_p = if (ok0) 1.0 else 0.0, .accept_floor = @min(eps, delta) };
    }
    std.mem.sort(Item, items, {}, struct {
        fn lt(_: void, a: Item, b: Item) bool {
            if (a.v != b.v) return a.v > b.v;
            return a.id < b.id;
        }
    }.lt);

    const k_lim: usize = if (sp.top_k > 0 and sp.top_k < V) sp.top_k else V;
    var z_k: f64 = 0;
    for (items[0..k_lim]) |it| {
        if (it.v > -std.math.inf(f32)) z_k += @exp(@as(f64, it.v - m));
    }
    const p_lim: f64 = @as(f64, @max(sp.top_p, 1.17549435e-38)) * z_k;

    var above: f64 = 0;
    var z_kept: f64 = 0;
    var ev_tot: f64 = 0;
    var draft_e: f64 = 0;
    var best_s: f32 = -std.math.inf(f32);
    var best_id: u32 = items[0].id;
    for (items[0..k_lim], 0..) |it, rank| {
        if (!(it.v > -std.math.inf(f32))) break;
        const e = @exp(@as(f64, it.v - m));
        const keep = (rank == 0) or ((sp.top_p >= 1.0 or above < p_lim) and (min_p <= 0.0 or it.v - m >= lmp));
        if (keep) {
            z_kept += e;
            const diff = @as(f64, it.v) - @as(f64, m);
            if (e > 0.0 and std.math.isFinite(diff)) ev_tot += e * diff;
            if (is_draft and it.id == d_id) draft_e = e;
            const s = (it.v - m) + drawGumbel(it.id, bk0, bk1);
            if (s > best_s or (s == best_s and it.id < best_id)) {
                best_s = s;
                best_id = it.id;
            }
        }
        above += e;
    }
    const p_d: f32 = if (is_draft and z_kept > 0.0) @floatCast(draft_e / z_kept) else 0.0;
    const neg_h: f64 = if (z_kept > 0.0) @min(0.0, ev_tot / z_kept - @log(z_kept)) else 0.0;
    const floor: f32 = @floatCast(@min(@as(f64, eps), @as(f64, delta) * @exp(neg_h)));
    return .{ .tok = best_id, .accept_p = p_d, .accept_floor = floor };
}

const testing = std.testing;

test "gumbel_reject: V=129280 temp=1.0 top_p=0.95 top_k=0 route-1/route-2/suppress/bonus zero stray id=0" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const V: usize = 129_280;
    const rows: usize = 4; // row 0: peaked (route-1), row 1: high-entropy (route-2), row 2: suppressed id=0, row 3: bonus

    const logits = try alloc.alloc(f32, rows * V);
    defer alloc.free(logits);

    // Row 0: peaked distribution (route-1 shortlist), id=0 is low
    for (0..V) |i| logits[i] = -12.0;
    logits[42] = 8.0;
    logits[1001] = 7.5;
    logits[77777] = 7.2;
    logits[129279] = 6.9;

    // Row 1: high-entropy flat-ish distribution (forces route-2 radix descent), id=0 is -10
    const r1 = logits[V .. 2 * V];
    for (0..V) |i| {
        const f: f32 = @floatFromInt(i % 251);
        r1[i] = -0.01 * f;
    }
    r1[0] = -10.0;

    // Row 2: suppressed id=0 (-inf) with moderate entropy
    const r2 = logits[2 * V .. 3 * V];
    for (0..V) |i| r2[i] = if (i % 64 == 0) 2.0 else -6.0;
    r2[0] = -std.math.inf(f32);

    // Row 3 (bonus): peaked at high id
    const r3 = logits[3 * V .. 4 * V];
    for (0..V) |i| r3[i] = -8.0;
    r3[123456] = 10.0;
    r3[65432] = 9.0;

    const v_arr = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{ @intCast(rows), @intCast(V) }, 2, .float32);
    defer _ = mlx.mlx_array_free(v_arr);

    const draft_ids = [_]u32{ 42, 500, 64, 0 };
    const keys = [_][6]u32{
        .{ 11, 22, 33, 44, 55, 66 },
        .{ 101, 202, 303, 404, 505, 606 },
        .{ 1001, 2002, 3003, 4004, 5005, 6006 },
        .{ 77, 88, 99, 111, 222, 333 },
    };
    const sp: SamplingParams = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 };

    const out = try reject(v_arr, null, &draft_ids, 0, sp, &keys, s);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const got = mlx.mlx_array_data_uint32(out) orelse return error.MlxArrayDataNull;

    for (0..rows) |r| {
        const ref = try cpuReferencePointMass(
            alloc,
            logits[r * V .. (r + 1) * V],
            draft_ids[r],
            r + 1 < rows,
            sp,
            keys[r][4],
            keys[r][5],
        );
        const got_acc = got[r * 2 + 0];
        const got_tok = got[r * 2 + 1];
        try testing.expect(got_tok != 0);
        try testing.expectEqual(ref.accept, got_acc);
        try testing.expectEqual(ref.tok, got_tok);
    }
}

test "gumbel_reject: 23-bit Gumbel uniform endpoints stay strictly in (0, 1)" {
    const u_min: f32 = (@as(f32, @floatFromInt(@as(u32, 0) >> 9)) + 0.5) * 1.1920928955078125e-7;
    const u_max: f32 = (@as(f32, @floatFromInt(@as(u32, 0xFFFF_FFFF) >> 9)) + 0.5) * 1.1920928955078125e-7;
    try testing.expect(u_min > 0.0 and u_min < 1.0);
    try testing.expect(u_max > 0.0 and u_max < 1.0);
    try testing.expect(std.math.isFinite(-@log(-@log(u_min))));
    try testing.expect(std.math.isFinite(-@log(-@log(u_max))));
}

test "gumbel_reject: route-2 flat vocab V=2048 top_p=0 keeps only token 0" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const V: usize = 2048;
    const logits = try alloc.alloc(f32, V);
    defer alloc.free(logits);
    @memset(logits, 0.0);
    const v_arr = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{ 1, @intCast(V) }, 2, .float32);
    defer _ = mlx.mlx_array_free(v_arr);
    const sp: SamplingParams = .{ .temperature = 1.0, .top_p = 0.0, .top_k = 0 };
    for (0..8) |trial| {
        const k0: u32 = @intCast(100 + trial * 17);
        const k1: u32 = @intCast(900 + trial * 31);
        const out = try sample1Row(v_arr, sp, k0, k1, s);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        const got = mlx.mlx_array_data_uint32(out) orelse return error.MlxArrayDataNull;
        try testing.expectEqual(@as(u32, 0), got[0]);
    }
}

test "gumbel_reject: large logit offset preserves Gumbel noise" {
    const sp: SamplingParams = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0 };
    const zero = [_]f32{ 0.0, 0.0 };
    const big = [_]f32{ 1e8, 1e8 };
    const ref0 = try cpuReferencePointMass(testing.allocator, &zero, 0, false, sp, 0, 77);
    const ref1 = try cpuReferencePointMass(testing.allocator, &big, 0, false, sp, 0, 77);
    try testing.expectEqual(ref0.tok, ref1.tok);
    if (!mlx.virtualGpu() and mlx.metalKernelsAvailable() and !mlx.noGpuBackend()) {
        const s = mlx.gpuStream();
        const a0 = mlx.mlx_array_new_data(&zero, &[_]c_int{ 1, 2 }, 2, .float32);
        defer _ = mlx.mlx_array_free(a0);
        const a1 = mlx.mlx_array_new_data(&big, &[_]c_int{ 1, 2 }, 2, .float32);
        defer _ = mlx.mlx_array_free(a1);
        const o0 = try sample1Row(a0, sp, 0, 77, s);
        defer _ = mlx.mlx_array_free(o0);
        const o1 = try sample1Row(a1, sp, 0, 77, s);
        defer _ = mlx.mlx_array_free(o1);
        try mlx.check(mlx.mlx_array_eval(o0));
        try mlx.check(mlx.mlx_array_eval(o1));
        const p0 = mlx.mlx_array_data_uint32(o0) orelse return error.MlxArrayDataNull;
        const p1 = mlx.mlx_array_data_uint32(o1) orelse return error.MlxArrayDataNull;
        try testing.expectEqual(ref0.tok, p0[0]);
        try testing.expectEqual(ref0.tok, p1[0]);
    }
}

test "gumbel_reject: 64-TG vs 1-TG bit-exact parity across route-1, route-2, unfiltered, and filtered" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const V: usize = 16_384;
    const logits = try alloc.alloc(f32, V);
    defer alloc.free(logits);
    const cases = [_]struct { flat: bool, sp: SamplingParams }{
        .{ .flat = false, .sp = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 } },
        .{ .flat = true, .sp = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 } },
        .{ .flat = false, .sp = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0 } },
        .{ .flat = false, .sp = .{ .temperature = 0.8, .top_p = 0.95, .top_k = 40, .min_p = 0.05 } },
    };
    for (cases) |tc| {
        for (0..V) |i| logits[i] = if (tc.flat) -0.002 * @as(f32, @floatFromInt(i % 500)) else -12.0;
        if (!tc.flat) {
            logits[42] = 8.0;
            logits[1001] = 7.5;
            logits[15000] = 7.2;
        }
        const v_arr = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{ 1, @intCast(V) }, 2, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        try mlx.check(mlx.mlx_array_eval(v_arr));
        for (0..8) |w| {
            const o1 = try sample1RowSingleTg(v_arr, tc.sp, @intCast(w * 13 + 5), @intCast(w * 29 + 7), s);
            defer _ = mlx.mlx_array_free(o1);
            const o64 = try sample1Row64(v_arr, tc.sp, @intCast(w * 13 + 5), @intCast(w * 29 + 7), s);
            defer _ = mlx.mlx_array_free(o64);
            try mlx.check(mlx.mlx_array_eval(o1));
            try mlx.check(mlx.mlx_array_eval(o64));
            const p1 = mlx.mlx_array_data_uint32(o1) orelse return error.MlxArrayDataNull;
            const p64 = mlx.mlx_array_data_uint32(o64) orelse return error.MlxArrayDataNull;
            try testing.expectEqual(p1[0], p64[0]);
        }
    }
}

test "gumbel_reject: +Inf strictly beats FLT_MAX and -0.0 ties +0.0 by lower ID" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const V: usize = 8192;
    const logits = try alloc.alloc(f32, V);
    defer alloc.free(logits);

    // +Inf at id=1 must strictly beat FLT_MAX at id=0 under top_k=1 (both 1-TG and 64-TG)
    @memset(logits, -std.math.inf(f32));
    logits[0] = std.math.floatMax(f32);
    logits[1] = std.math.inf(f32);
    const inf_arr = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{ 1, @intCast(V) }, 2, .float32);
    defer _ = mlx.mlx_array_free(inf_arr);
    const sp_k1: SamplingParams = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 1 };
    const o1_inf = try sample1RowSingleTg(inf_arr, sp_k1, 11, 22, s);
    defer _ = mlx.mlx_array_free(o1_inf);
    const o64_inf = try sample1Row64(inf_arr, sp_k1, 11, 22, s);
    defer _ = mlx.mlx_array_free(o64_inf);
    try mlx.check(mlx.mlx_array_eval(o1_inf));
    try mlx.check(mlx.mlx_array_eval(o64_inf));
    try testing.expectEqual(@as(u32, 1), (mlx.mlx_array_data_uint32(o1_inf) orelse return error.MlxArrayDataNull)[0]);
    try testing.expectEqual(@as(u32, 1), (mlx.mlx_array_data_uint32(o64_inf) orelse return error.MlxArrayDataNull)[0]);

    // -0.0 at id=0 must tie +0.0 at id=1 and pick lower ID 0 under top_k=1
    @memset(logits, -10.0);
    logits[0] = -0.0;
    logits[1] = 0.0;
    const z_arr = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{ 1, @intCast(V) }, 2, .float32);
    defer _ = mlx.mlx_array_free(z_arr);
    const o1_z = try sample1RowSingleTg(z_arr, sp_k1, 33, 44, s);
    defer _ = mlx.mlx_array_free(o1_z);
    const o64_z = try sample1Row64(z_arr, sp_k1, 33, 44, s);
    defer _ = mlx.mlx_array_free(o64_z);
    try mlx.check(mlx.mlx_array_eval(o1_z));
    try mlx.check(mlx.mlx_array_eval(o64_z));
    try testing.expectEqual(@as(u32, 0), (mlx.mlx_array_data_uint32(o1_z) orelse return error.MlxArrayDataNull)[0]);
    try testing.expectEqual(@as(u32, 0), (mlx.mlx_array_data_uint32(o64_z) orelse return error.MlxArrayDataNull)[0]);
}

test "typicalVerify: V=248320 route-1/route-2/min_p/suppress_mask matches CPU reference" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const V: usize = 248_320;
    const m: u32 = 3;
    const rows: usize = 1 + m;

    const logits = try alloc.alloc(f32, rows * V);
    defer alloc.free(logits);
    var prng = std.Random.DefaultPrng.init(0x5A17_BEEF);
    const rng = prng.random();
    for (0..rows) |r| {
        const row = logits[r * V ..][0..V];
        for (row, 0..) |*x, i| {
            // Row 1 is flat high-entropy (exercises route-2 when top_k=0); others peaked (route-1).
            x.* = if (r == 1)
                (if (i < 4096) rng.float(f32) * 0.25 else -12.0)
            else
                rng.floatNorm(f32) * 2.0 - 4.0 + @as(f32, if (i % 9973 == 0) 9.0 else 0.0);
        }
    }
    const mask_buf = try alloc.alloc(bool, V);
    defer alloc.free(mask_buf);
    @memset(mask_buf, false);
    mask_buf[0] = true; // suppresses row 0's draft id 0
    mask_buf[9973] = true;
    const mask_arr = mlx.mlx_array_new_data(mask_buf.ptr, &[_]c_int{@intCast(V)}, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask_arr);

    const draft_ids = [_]i32{ 0, 7, 19946 };
    const draft_arr = mlx.mlx_array_new_data(&draft_ids, &[_]c_int{m}, 1, .int32);
    defer _ = mlx.mlx_array_free(draft_arr);

    const keys = [_][2]u32{ .{ 11, 22 }, .{ 33, 44 }, .{ 55, 66 }, .{ 77, 88 } };
    const v_f32 = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{ @intCast(rows), @intCast(V) }, 2, .float32);
    defer _ = mlx.mlx_array_free(v_f32);

    const cases = [_]SamplingParams{
        .{ .temperature = 0.8, .top_p = 0.95, .top_k = 20, .suppress_mask = mask_arr },
        .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0, .min_p = 0.05 },
    };
    for (cases) |sp| {
        var out = try typicalVerify(v_f32, draft_arr, m, sp, 0.2, 1.0, &keys, s);
        defer out.deinit();
        try mlx.check(mlx.mlx_array_eval(out.corr_samples));
        try mlx.check(mlx.mlx_array_eval(out.accept_p));
        try mlx.check(mlx.mlx_array_eval(out.accept_floor));
        const corr = mlx.mlx_array_data_int32(out.corr_samples) orelse return error.MlxArrayDataNull;
        const ap = mlx.mlx_array_data_float32(out.accept_p) orelse return error.MlxArrayDataNull;
        const af = mlx.mlx_array_data_float32(out.accept_floor) orelse return error.MlxArrayDataNull;
        const mk_opt: ?[]const bool = if (sp.suppress_mask != null) mask_buf else null;
        for (0..rows) |r| {
            const did: u32 = if (r < m) @intCast(draft_ids[r]) else 0;
            const ref = try cpuReferenceTypicalVerify(alloc, logits[r * V ..][0..V], mk_opt, did, r < m, sp, 0.2, 1.0, keys[r][0], keys[r][1]);
            try testing.expectEqual(@as(i32, @intCast(ref.tok)), corr[r]);
            if (r < m) {
                try testing.expectApproxEqAbs(ref.accept_p, ap[r], 1e-4);
                try testing.expectApproxEqAbs(ref.accept_floor, af[r], 1e-4);
                if (sp.suppress_mask != null and r == 0) try testing.expectEqual(@as(f32, 0.0), ap[r]);
            }
        }
    }
}

test "typicalVerify: non-finite logits produce finite probs/floors and valid tokens" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const V: usize = 1024;
    const m: u32 = 2;
    const rows: usize = 3;
    var logits: [rows * V]f32 = @splat(-std.math.inf(f32));
    // Row 0: NaN + finite + +Inf; Row 1: all -Inf; Row 2 (bonus): finite + NaN.
    logits[0] = std.math.nan(f32);
    logits[1] = 2.0;
    logits[2] = std.math.inf(f32);
    logits[2 * V + 5] = 1.5;
    logits[2 * V + 6] = std.math.nan(f32);

    const v_arr = mlx.mlx_array_new_data(&logits, &[_]c_int{ rows, V }, 2, .float32);
    defer _ = mlx.mlx_array_free(v_arr);
    const dids = [_]i32{ 2, 0 };
    const d_arr = mlx.mlx_array_new_data(&dids, &[_]c_int{m}, 1, .int32);
    defer _ = mlx.mlx_array_free(d_arr);
    const keys = [_][2]u32{ .{ 1, 2 }, .{ 3, 4 }, .{ 5, 6 } };

    var out = try typicalVerify(v_arr, d_arr, m, .{ .temperature = 0.8, .top_p = 0.95, .top_k = 20 }, 0.2, 1.0, &keys, s);
    defer out.deinit();
    try mlx.check(mlx.mlx_array_eval(out.corr_samples));
    try mlx.check(mlx.mlx_array_eval(out.accept_p));
    try mlx.check(mlx.mlx_array_eval(out.accept_floor));
    const corr = mlx.mlx_array_data_int32(out.corr_samples) orelse return error.MlxArrayDataNull;
    const ap = mlx.mlx_array_data_float32(out.accept_p) orelse return error.MlxArrayDataNull;
    const af = mlx.mlx_array_data_float32(out.accept_floor) orelse return error.MlxArrayDataNull;
    try testing.expectEqual(@as(i32, 2), corr[0]);
    try testing.expectEqual(@as(i32, 0), corr[1]);
    try testing.expectEqual(@as(i32, 5), corr[2]);
    for (0..m) |r| {
        try testing.expect(std.math.isFinite(ap[r]) and ap[r] >= 0.0 and ap[r] <= 1.0);
        try testing.expect(std.math.isFinite(af[r]) and af[r] >= 0.0 and af[r] <= 1.0);
    }
}

test "typicalVerify and exactPointMassVerify: route-0 unfiltered, route-2 flat/min_p, mask, and edge cases" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const V: usize = 8192;
    const m: u32 = 3;
    const rows: usize = 1 + m;

    const logits = try alloc.alloc(f32, rows * V);
    defer alloc.free(logits);
    var prng = std.Random.DefaultPrng.init(0x7091_CAFE);
    const rng = prng.random();
    for (0..rows) |r| {
        const row = logits[r * V ..][0..V];
        for (row, 0..) |*x, i| {
            // Row 0: flat high-entropy (forces route-2 radix); row 1: peaked; row 2: min_p tail; row 3: bonus.
            x.* = if (r == 0)
                rng.float(f32) * 0.2
            else
                rng.floatNorm(f32) * 2.0 - 3.0 + @as(f32, if (i % 997 == 0) 7.5 else 0.0);
        }
    }
    const mask_buf = try alloc.alloc(bool, V);
    defer alloc.free(mask_buf);
    @memset(mask_buf, false);
    mask_buf[0] = true;
    mask_buf[997] = true;
    mask_buf[V - 1] = true;
    const mask_arr = mlx.mlx_array_new_data(mask_buf.ptr, &[_]c_int{@intCast(V)}, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask_arr);

    // Include masked draft id (0) and negative/out-of-range draft id (-1) to verify safe handling.
    const draft_ids = [_]i32{ 0, 1994, -1 };
    const draft_arr = mlx.mlx_array_new_data(&draft_ids, &[_]c_int{m}, 1, .int32);
    defer _ = mlx.mlx_array_free(draft_arr);
    const keys = [_][2]u32{ .{ 101, 202 }, .{ 303, 404 }, .{ 505, 606 }, .{ 707, 808 } };

    const v_f32 = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{ @intCast(rows), @intCast(V) }, 2, .float32);
    defer _ = mlx.mlx_array_free(v_f32);
    var v_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_bf16);
    try mlx.check(mlx.mlx_astype(&v_bf16, v_f32, .bfloat16, s));
    var v_bf16_rt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_bf16_rt);
    try mlx.check(mlx.mlx_astype(&v_bf16_rt, v_bf16, .float32, s));
    try mlx.check(mlx.mlx_array_eval(v_bf16_rt));
    const bf16_host = (mlx.mlx_array_data_float32(v_bf16_rt) orelse return error.MlxArrayDataNull)[0 .. rows * V];

    const cases = [_]SamplingParams{
        .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .suppress_mask = mask_arr }, // Route 0 unfiltered + mask
        .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.05 }, // Route 2 min_p-only
        .{ .temperature = 2.0, .top_p = 0.99, .top_k = 0, .suppress_mask = mask_arr }, // Route 2 flat radix + mask
        .{ .temperature = 0.8, .top_p = 0.95, .top_k = 20, .suppress_mask = mask_arr }, // Route 1 shortlist + mask
    };
    const inputs = [_]struct { arr: mlx.mlx_array, host: []const f32 }{
        .{ .arr = v_f32, .host = logits },
        .{ .arr = v_bf16, .host = bf16_host },
    };

    for (inputs) |inp| {
        for (cases) |sp| {
            var tv = try typicalVerify(inp.arr, draft_arr, m, sp, 0.2, 1.0, &keys, s);
            defer tv.deinit();
            const pm = try exactPointMassVerify(inp.arr, m, sp, &keys, s);
            defer _ = mlx.mlx_array_free(pm);
            try mlx.check(mlx.mlx_array_eval(tv.corr_samples));
            try mlx.check(mlx.mlx_array_eval(tv.accept_p));
            try mlx.check(mlx.mlx_array_eval(tv.accept_floor));
            try mlx.check(mlx.mlx_array_eval(pm));
            const corr = mlx.mlx_array_data_int32(tv.corr_samples) orelse return error.MlxArrayDataNull;
            const ap = mlx.mlx_array_data_float32(tv.accept_p) orelse return error.MlxArrayDataNull;
            const af = mlx.mlx_array_data_float32(tv.accept_floor) orelse return error.MlxArrayDataNull;
            const pm_corr = mlx.mlx_array_data_int32(pm) orelse return error.MlxArrayDataNull;
            const mk_opt: ?[]const bool = if (sp.suppress_mask != null) mask_buf else null;
            for (0..rows) |r| {
                const raw_did = if (r < m) draft_ids[r] else 0;
                const did: u32 = if (raw_did >= 0) @intCast(raw_did) else std.math.maxInt(u32);
                const ref = try cpuReferenceTypicalVerify(alloc, inp.host[r * V ..][0..V], mk_opt, did, r < m, sp, 0.2, 1.0, keys[r][0], keys[r][1]);
                try testing.expectEqual(@as(i32, @intCast(ref.tok)), corr[r]);
                try testing.expectEqual(@as(i32, @intCast(ref.tok)), pm_corr[r]);
                if (sp.suppress_mask != null) try testing.expect(!mask_buf[@intCast(pm_corr[r])]);
                if (r < m) {
                    try testing.expectApproxEqAbs(ref.accept_p, ap[r], 1e-4);
                    try testing.expectApproxEqAbs(ref.accept_floor, af[r], 1e-4);
                    if (raw_did < 0) try testing.expectEqual(@as(f32, 0.0), ap[r]);
                }
            }
        }
    }

    // All-masked row + +Inf beating FLT_MAX + InvalidShape validation.
    var all_mask: [64]bool = @splat(true);
    const all_mask_arr = mlx.mlx_array_new_data(&all_mask, &[_]c_int{64}, 1, .bool_);
    defer _ = mlx.mlx_array_free(all_mask_arr);
    var small_logits: [2 * 64]f32 = @splat(0.0);
    small_logits[0] = std.math.floatMax(f32);
    small_logits[1] = std.math.inf(f32);
    const small_arr = mlx.mlx_array_new_data(&small_logits, &[_]c_int{ 2, 64 }, 2, .float32);
    defer _ = mlx.mlx_array_free(small_arr);
    const one_d = [_]i32{0};
    const one_d_arr = mlx.mlx_array_new_data(&one_d, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(one_d_arr);
    const two_keys = [_][2]u32{ .{ 1, 2 }, .{ 3, 4 } };

    var all_masked_out = try typicalVerify(small_arr, one_d_arr, 1, .{ .temperature = 1.0, .suppress_mask = all_mask_arr }, 0.2, 1.0, &two_keys, s);
    defer all_masked_out.deinit();
    try mlx.check(mlx.mlx_array_eval(all_masked_out.corr_samples));
    try mlx.check(mlx.mlx_array_eval(all_masked_out.accept_p));
    try testing.expectEqual(@as(i32, 0), (mlx.mlx_array_data_int32(all_masked_out.corr_samples) orelse return error.MlxArrayDataNull)[0]);
    try testing.expectEqual(@as(f32, 0.0), (mlx.mlx_array_data_float32(all_masked_out.accept_p) orelse return error.MlxArrayDataNull)[0]);

    const inf_pm = try exactPointMassVerify(small_arr, 1, .{ .temperature = 1.0, .top_k = 1 }, &two_keys, s);
    defer _ = mlx.mlx_array_free(inf_pm);
    try mlx.check(mlx.mlx_array_eval(inf_pm));
    try testing.expectEqual(@as(i32, 1), (mlx.mlx_array_data_int32(inf_pm) orelse return error.MlxArrayDataNull)[0]);

    // Wrong total element count must fail cleanly with InvalidShape.
    try testing.expectError(error.InvalidShape, exactPointMassVerify(small_arr, 2, .{ .temperature = 1.0 }, &[_][2]u32{ .{ 1, 2 }, .{ 3, 4 }, .{ 5, 6 } }, s));
}
