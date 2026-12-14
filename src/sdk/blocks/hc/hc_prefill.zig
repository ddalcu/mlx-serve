//! The hyper-connection read at prefill widths (Metal): the pending write + RMS norm + inject projection in one
//! kernel, then the mix, or on NAX the up projection with the mix in its epilogue (`upMix`).
const std = @import("std");
const env = @import("../../../env.zig");
const kernel_text = @import("../../../mlx/kernels.zig");
const kernelSource = kernel_text.source;
/// The norm runs a thread per 4 hidden values, 1024 a group at hidden 4096: it takes the 1024-thread bound.
pub const norm_source = kernelSource("kernels/hc/hc_prefill_norm.metal") ++ kernel_text.tg1024_tail;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const naxAvailable = @import("../../../mlx/device.zig").naxAvailable;
const MAX_BATCH_ROWS = @import("../../bases/run.zig").MAX_BATCH_ROWS;

var kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var upmix_kernel: ?mlx.mlx_fast_metal_kernel = null;
var announced = false;
var upmix_announced = false;

// Include the final remainder that the chunker may merge into an 8192-token chunk.
pub const max_seq: c_int = 8192 + @as(c_int, @intCast(@import("../../bases/run.zig").TAIL_MERGE_MAX)) - 1;



pub fn eligible(batch: c_int, seq: c_int, hc: u32, hidden: u32, inject: mlx.mlx_array, dtype: mlx.mlx_dtype) bool {
    return inject.ctx != null and dtype == .bfloat16 and mlx.mlx_array_dtype(inject) == .bfloat16 and geometry(batch, seq) and hc >= 1 and hc <= 8 and hidden >= 128 and hidden <= 4096 and hidden % 128 == 0;
}

fn geometry(batch: c_int, seq: c_int) bool {
    if (batch < 1 or seq < 1) return false;
    const rows: i64 = @as(i64, batch) * seq;
    if (rows > @as(i64, max_seq)) return false;
    if (seq == 1) return naxAvailable() and batch >= 8 and batch <= MAX_BATCH_ROWS;
    if (batch >= 2 and batch <= MAX_BATCH_ROWS and seq <= 15) {
        return if (naxAvailable()) rows >= 8 else rows > 16;
    }
    return batch <= 2 and seq > 16;
}

pub const Pending = struct { out: mlx.mlx_array, inj: mlx.mlx_array };
pub const Norm = struct {
    normalized: mlx.mlx_array,
    raw_inject: mlx.mlx_array,
    stream: mlx.mlx_array,

    pub fn deinit(self: Norm) void {
        _ = mlx.mlx_array_free(self.normalized);
        _ = mlx.mlx_array_free(self.raw_inject);
        _ = mlx.mlx_array_free(self.stream);
    }
};

fn getKernel(which: usize) !mlx.mlx_fast_metal_kernel {
    if (kernels[which]) |k| return k;
    const ni = [_][*:0]const u8{ "x", "w", "eps", "wo", "wi", "iw" };
    const no = [_][*:0]const u8{ "normed", "stream", "raw" };
    const mi = [_][*:0]const u8{ "up", "normed", "sigtab", "rows" };
    const mo = [_][*:0]const u8{"out"};
    const ins = if (which == 0) mlx.mlx_vector_string_new_data(&ni, ni.len) else mlx.mlx_vector_string_new_data(&mi, mi.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = if (which == 0) mlx.mlx_vector_string_new_data(&no, no.len) else mlx.mlx_vector_string_new_data(&mo, mo.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_metal_kernel_new(if (which == 0) "msv_hc_prefill_norm" else "msv_hc_prefill_mix", ins, outs, if (which == 0) norm_source else kernelSource("kernels/hc/hc_prefill_mix.metal"), if (which == 0) kernel_text.tg1024_header else "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernels[which] = k;
    return k;
}

pub fn norm(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, iw: mlx.mlx_array, eps: mlx.mlx_array, batch: c_int, seq: c_int, pending: ?Pending) !?Norm {
    if (!mlx.streamIsGpu(s) or !geometry(batch, seq) or iw.ctx == null) return null;
    const ws = mlx.getShape(w);
    if (ws.len != 2) return null;
    const hc = ws[0];
    const hidden = ws[1];
    if (hc < 1 or hc > 8 or hidden < 128 or hidden > 4096 or @mod(hidden, 128) != 0) return null;
    const width = hc * hidden;
    if (mlx.mlx_array_size(x) != @as(usize, @intCast(batch * seq * width)) or mlx.mlx_array_size(iw) != @as(usize, @intCast(width * hc))) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16 or mlx.mlx_array_dtype(iw) != .bfloat16) return null;
    if (pending) |p| if (mlx.mlx_array_dtype(p.out) != .bfloat16 or mlx.mlx_array_dtype(p.inj) != .bfloat16) return null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ batch, seq, hc, hidden };
    const xsh = if (pending != null) [_]c_int{ batch, seq, width } else [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &xsh, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, seq, hc }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, batch * seq * @divTrunc(hidden, 4), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @divTrunc(hidden, 4), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", hidden));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WR", @intFromBool(pending != null)));
    const arrays = [_]mlx.mlx_array{ x, w, eps, if (pending) |p| p.out else x, if (pending) |p| p.inj else x, iw };
    const ins = mlx.mlx_vector_array_new_data(&arrays, arrays.len);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try getKernel(0), ins, cfg, s));
    var normalized = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(normalized);
    var stream = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(stream);
    try mlx.check(mlx.mlx_vector_array_get(&normalized, outs, 0));
    if (pending != null) try mlx.check(mlx.mlx_vector_array_get(&stream, outs, 1)) else try mlx.check(mlx.mlx_array_set(&stream, x));
    var raw = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(raw);
    try mlx.check(mlx.mlx_vector_array_get(&raw, outs, 2));
    // Keep the prefill engagement visible after a short server readiness probe.
    if (!announced and seq >= 512) {
        announced = true;
        log.info("[hc-prefill] engaged: S={d} B={d} pending={} fused_inject=true\n", .{ seq, batch, pending != null });
    }
    return .{ .normalized = normalized, .raw_inject = raw, .stream = stream };
}

// Use MLX sigmoid for every BF16 bit pattern, including rounding-boundary inputs.
pub fn sigmoidTable(s: mlx.mlx_stream) !mlx.mlx_array {
    return @import("../mlp/fused_activations.zig").sigmoidTableFor(s, .bfloat16);
}

pub fn mix(s: mlx.mlx_stream, up: mlx.mlx_array, normalized: mlx.mlx_array, batch: c_int, seq: c_int) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !geometry(batch, seq) or mlx.mlx_array_dtype(up) != .bfloat16 or mlx.mlx_array_dtype(normalized) != .bfloat16) return null;
    const shape4 = mlx.getShape(normalized);
    if (shape4.len != 4) return null;
    const hc = shape4[2];
    const hidden = shape4[3];
    if (hc < 1 or hc > 8 or hidden < 128 or hidden > 4096 or @mod(hidden, 128) != 0) return null;
    const count = @as(usize, @intCast(batch * seq * hc * hidden));
    if (mlx.mlx_array_size(up) != count or mlx.mlx_array_size(normalized) != count) return null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ batch, seq, hidden };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, batch * seq * hidden, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", hidden));
    const rows = mlx.mlx_array_new_int(batch * seq);
    defer _ = mlx.mlx_array_free(rows);
    const ins = mlx.mlx_vector_array_new_data(&.{ up, normalized, try sigmoidTable(s), rows }, 4);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try getKernel(1), ins, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// Whether MLX's quantized matmul takes its unsplit NAX tile loop at this shape (MLX splits K for few output tiles,
/// which sums in another order): only there does `upMix` reproduce its bits.
pub fn plainQmmNax(rows: c_int, n: c_int, rank: c_int) bool {
    const t64 = @divTrunc(n + 63, 64) * @divTrunc(rows + 63, 64);
    const t32 = @divTrunc(n + 31, 32) * @divTrunc(rows + 31, 32);
    // NAX needs two aligned partitions of at least 256 columns. The generic
    // split-K fallback independently targets 512 groups of 32 x 32.
    const nax_splits = t64 <= 128 and rank >= 512 and @mod(rank, 128) == 0;
    return rows > 32 and !nax_splits and t32 > 256;
}

/// The up projection with `mix` in its epilogue on the tensor units (4 streams, group 64): MLX's qmm_t_nax tile loop
/// in its K order, so the result is bit-equal to `qmatmul` then `mix` and the [rows, 4 * hidden] product is never
/// written. Null where MLX itself would take another kernel or the layout is not served.
pub fn upMix(s: mlx.mlx_stream, act: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, normalized: mlx.mlx_array, bits: u32, group: u32, batch: c_int, seq: c_int) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !geometry(batch, seq) or !@import("../../../mlx/device.zig").naxAvailable()) return null;
    if (group != 64 or (bits != 4 and bits != 5 and bits != 6 and bits != 8) or bi.ctx == null) return null;
    const n4 = mlx.getShape(normalized);
    const as = mlx.getShape(act);
    if (n4.len != 4 or n4[2] != 4 or as.len < 2) return null;
    const hidden = n4[3];
    const r = as[as.len - 1];
    const rows = batch * seq;
    if (@mod(hidden, 16) != 0 or @mod(r, 64) != 0 or mlx.mlx_array_size(act) != @as(usize, @intCast(rows * r))) return null;
    if (!plainQmmNax(rows, 4 * hidden, r)) return null;
    if (mlx.mlx_array_dtype(act) != .bfloat16 or mlx.mlx_array_dtype(normalized) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or
        mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bi) != .bfloat16) return null;
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(sc);
    if (ws.len != 2 or ws[0] != 4 * hidden or @as(i64, ws[1]) * 32 != @as(i64, r) * bits or ss.len != 2 or ss[0] != 4 * hidden or ss[1] != @divExact(r, 64)) return null;
    if (upmix_kernel == null) {
        const ins = [_][*:0]const u8{ "act", "w", "scales", "biases", "xn", "sigtab" };
        const outs = [_][*:0]const u8{"mixed"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_hc_prefill_upmix", iv, ov, kernelSource("kernels/hc/hc_prefill_upmix.metal"), kernelSource("kernels/hc/hc_prefill_nax_header.metal"), true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        upmix_kernel = k;
    }
    var a2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a2);
    try mlx.check(mlx.mlx_reshape(&a2, act, &[_]c_int{ rows, r }, 2, s));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, seq, hidden }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128 * @divExact(hidden, 16), @divTrunc(rows + 63, 64), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", r));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", hidden));
    const ins = mlx.mlx_vector_array_new_data(&.{ a2, w, sc, bi, normalized, try sigmoidTable(s) }, 6);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, upmix_kernel.?, ins, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    if (!upmix_announced and seq >= 512) {
        upmix_announced = true;
        log.info("[hc-prefill] up+mix NAX engaged: S={d} H={d} R={d} bits={d}\n", .{ seq, hidden, r, bits });
    }
    return out;
}

test "hc prefill up+mix: bit-equal to the quantized up projection then the mix, declines off its shapes" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const rand = @import("../attention/attn256.zig").attn256RandBf16;
    const maxDiff = @import("../attention/attn256.zig").attn256MaxDiff;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x7e5d);
    const rnd = prng.random();
    // seq, hidden, low rank, bits: Qwen4 (4 x 2048, 256) and Flash Next (4 x 2560, 320) at prefill widths.
    for ([_][4]c_int{ .{ 64, 2048, 256, 8 }, .{ 65, 2048, 256, 8 }, .{ 300, 2048, 256, 4 }, .{ 2048, 2560, 320, 8 }, .{ 4097, 2048, 256, 6 }, .{ 8703, 2048, 256, 8 } }) |c| {
        const seq = c[0];
        const hidden = c[1];
        const r = c[2];
        const bits: u32 = @intCast(c[3]);
        const act = try rand(rnd, &.{ 1, seq, r }, s);
        defer _ = mlx.mlx_array_free(act);
        const normed = try rand(rnd, &.{ 1, seq, 4, hidden }, s);
        defer _ = mlx.mlx_array_free(normed);
        const wf = try rand(rnd, &.{ 4 * hidden, r }, s);
        defer _ = mlx.mlx_array_free(wf);
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, wf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var q: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (q) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (&q, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
        var up = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up);
        try mlx.check(mlx.mlx_quantized_matmul(&up, act, q[0], q[1], q[2], true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", s));
        var up4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up4);
        try mlx.check(mlx.mlx_reshape(&up4, up, &[_]c_int{ 1, seq, 4, hidden }, 4, s));
        const want = (try mix(s, up4, normed, 1, seq)).?;
        defer _ = mlx.mlx_array_free(want);
        const got = (try upMix(s, act, q[0], q[1], q[2], normed, bits, 64, 1, seq)) orelse return error.UpMixDeclined;
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqual(@as(f32, 0), try maxDiff(got, want, s));
        try std.testing.expect((try upMix(s, act, q[0], q[1], q[2], normed, bits, 32, 1, seq)) == null);
    }
}

test "HC upMix accepts a single NAX partition at 64 rows" {
    try std.testing.expect(plainQmmNax(64, 8192, 256));
    try std.testing.expect(!plainQmmNax(64, 8192, 512));
    try std.testing.expect(!plainQmmNax(64, 4096, 320));
    try std.testing.expect(!plainQmmNax(32, 8192, 256));
    try std.testing.expect(plainQmmNax(192, 8192, 512));
}
