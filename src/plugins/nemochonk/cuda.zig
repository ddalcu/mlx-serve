//! Packed GDP projections, head-major Householder terms and verification history are specific to NemoChonk.
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const source = @import("../../mlx/kernels.zig").source;
const gpu = @import("../../sdk/blocks/cuda_launch.zig");
const Config = @import("config.zig").Config;
const GdpWeights = @import("weights.zig").GdpWeights;
const kernels = @import("kernels.zig");
const Array = mlx.mlx_array;
const shape = mlx.getShape;

pub const Layout = struct {
    heads: c_int,
    dk: c_int,
    dv: c_int,
    terms: c_int,
    taps: c_int,

    pub fn channels(l: Layout) c_int {
        return l.heads * (l.dk + l.terms * (l.dk + l.dv));
    }

    fn args(l: Layout, capture: bool) [6]gpu.Arg {
        const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(l.dk)));
        return .{
            .{ "DK", l.dk },     .{ "DV", l.dv },                 .{ "TERMS", l.terms },
            .{ "TAPS", l.taps }, .{ "Q_SCALE", @bitCast(scale) }, .{ "SAVE_HISTORY", @intFromBool(capture) },
        };
    }

    fn historyShape(l: Layout, t: c_int, capture: bool) [3]c_int {
        const rows = if (capture) t else 0;
        return .{ 1, l.taps - 1 + rows, l.channels() };
    }
};

fn refuse(comptime why: []const u8) ?Layout {
    _ = gpu.decline("NemoChonk GDP", why);
    return null;
}

pub fn layoutOf(projected: Array, w: *const GdpWeights) ?Layout {
    if (mlx.mlx_array_dtype(projected) != .bfloat16) return refuse("projection must be BF16");
    for ([_]Array{ w.exp_a, w.dt_bias, w.conv_w_f32, w.o_norm_f32 }) |x| {
        if (x.ctx == null or mlx.mlx_array_dtype(x) != .float32) return refuse("expected F32 decay, bias, convolution and norm weights");
    }
    const p = shape(projected);
    const a = shape(w.exp_a);
    const n = shape(w.o_norm_f32);
    const c = shape(w.conv_w_f32);
    if (p.len != 3 or p[0] != 1 or p[1] < 1 or p[1] > std.math.maxInt(c_int) / 32)
        return refuse("expected a nonempty [1, rows, channels] projection within the CUDA grid");
    if (a.len != 1 or a[0] < 1 or a[0] > 65535 or !std.mem.eql(c_int, a, shape(w.dt_bias)))
        return refuse("expected one decay and bias per head, up to 65535 heads");
    const h = a[0];
    if (n.len != 4 or n[0] != 1 or n[1] != 1 or n[2] != h) return refuse("expected per-head norm [1, 1, heads, Dv]");
    const dv = n[3];
    if (dv < 32 or dv > 128 or @rem(dv, 32) != 0) return refuse("value width must be 32, 64, 96 or 128");
    if (c.len != 3 or c[2] != 1 or c[1] < 2 or c[1] > 16) return refuse("expected depthwise convolution with 2 to 16 taps");
    if (@as(i64, c[0]) * c[1] > std.math.maxInt(c_int)) return refuse("convolution weights exceed 32-bit indexing");
    if (c[0] <= 0 or p[2] <= c[0] or @rem(c[0], h) != 0 or @rem(p[2], h) != 0)
        return refuse("incomplete packed projection or convolution heads");

    // Each head adds Dv gate channels, one decay and one beta per term after QKV.
    const terms = @divExact(p[2] - c[0], h) - dv - 1;
    if (terms < 1 or terms > 8) return refuse("expected 1 to 8 Householder terms");
    const qk = @divExact(c[0], h) - terms * dv;
    if (@rem(qk, terms + 1) != 0) return refuse("incomplete query and key groups");
    const dk = @divExact(qk, terms + 1);
    if (dk != 64 and dk != 128) return refuse("key width must be 64 or 128");
    return .{ .heads = h, .dk = dk, .dv = dv, .terms = terms, .taps = c[1] };
}

const dir = "plugins/nemochonk/kernels/";
const reduce = "#include <cooperative_groups/reduce.h>\n";
const math = "#include \"mlx/backend/cuda/device/binary_ops.cuh\"\n" ++ reduce;
const prework = source(dir ++ "gdp_prework.cu");
const recurrence = source(dir ++ "gdp_recur.cu");
const norm = source(dir ++ "gdp_gatenorm.cu");
const fused = std.fmt.comptimePrint(source(dir ++ "gdp_decode.fmt.cu"), .{ prework, recurrence, norm });
const inputs = [_][*:0]const u8{ "projected", "history", "conv", "exp_a", "bias", "floor_log" };

fn preInputs(sc: *Scope, projected: Array, history: Array, w: *const GdpWeights, floor: ?f32) ![inputs.len]Array {
    return .{ projected, history, w.conv_w_f32, w.exp_a, w.dt_bias, try sc.scalar(floor orelse -std.math.inf(f32)) };
}

pub const Prepared = struct { q: Array, k: Array, v: Array, decay: Array, beta: Array, history: Array };

pub fn prepare(sc: *Scope, l: Layout, projected: Array, history: Array, w: *const GdpWeights, floor: ?f32, capture: bool) !Prepared {
    const t = shape(projected)[1];
    const h = l.heads;
    const kernel = gpu.Kernel{
        .name = "nemochonk_gdp_prework",
        .body = prework,
        .header = math,
        .inputs = &inputs,
        .outputs = &.{ "q", "k", "v", "decay", "beta", "history_out" },
    };
    const out = try gpu.launchScope(sc, kernel, try preInputs(sc, projected, history, w, floor), .{
        .{ .shape = &.{ 1, t, h, l.dk }, .dtype = .float32 },
        .{ .shape = &.{ 1, t, h, l.terms, l.dk }, .dtype = .float32 },
        .{ .shape = &.{ 1, t, h, l.terms, l.dv }, .dtype = .float32 },
        .{ .shape = &.{ 1, t, h }, .dtype = .float32 },
        .{ .shape = &.{ 1, t, h, l.terms }, .dtype = .float32 },
        .{ .shape = &l.historyShape(t, capture), .dtype = .bfloat16 },
    }, .{ 32 * t, h, 1 + 2 * l.terms }, .{ 32, 1, 1 }, &l.args(capture));
    return .{ .q = out[0], .k = out[1], .v = out[2], .decay = out[3], .beta = out[4], .history = out[5] };
}

pub fn recur(sc: *Scope, p: Prepared, state: Array, capture: bool) !kernels.GdpResult {
    const t = shape(p.q)[1];
    const h = shape(p.q)[2];
    const dk = shape(p.q)[3];
    const dv = shape(p.v)[4];
    const terms = shape(p.v)[3];
    const rows: c_int = if (t < 64) 1 else if (@rem(dv, 64) == 0) 16 else 8;
    const outputs = [_]gpu.Output{
        .{ .shape = &.{ 1, t, h, dv }, .dtype = .float32 },
        .{ .shape = shape(state), .dtype = .float32 },
        .{ .shape = &.{ t, 1, h, dv, dk }, .dtype = .float32 },
    };
    switch (capture) {
        inline else => |save| {
            const kernel = gpu.Kernel{
                .name = if (save) "nemochonk_gdp_recur_seq" else "nemochonk_gdp_recur",
                .body = recurrence,
                .header = reduce ++ if (save) "#define GDP_CAPTURE\n" else "",
                .inputs = &.{ "q", "k", "v", "decay", "beta", "initial" },
                .outputs = if (save) &.{ "y", "last", "seq" } else &.{ "y", "last" },
            };
            const out = try gpu.launchScope(
                sc,
                kernel,
                .{ p.q, p.k, p.v, p.decay, p.beta, state },
                outputs[0..kernel.outputs.len].*,
                .{ 32, @divExact(dv, rows), h },
                .{ 32, 4, 1 },
                &.{ .{ "DK", dk }, .{ "DV", dv }, .{ "TERMS", terms }, .{ "ROWS", rows } },
            );
            return .{ .y = out[0], .state = out[1], .state_seq = if (save) out[2] else .{} };
        },
    }
}

const Result = struct { flat: Array, state: Array, tail: Array, raw: Array, seq: Array };

// Verify writes the complete rollback history. Its last W-1 rows are the live cache.
fn resultOf(sc: *Scope, flat: Array, history: Array, state: Array, seq: Array) !Result {
    const capture = seq.ctx != null;
    const tail = if (capture) try sc.slice(history, 1, shape(flat)[1], shape(history)[1]) else history;
    return .{ .flat = flat, .state = state, .tail = tail, .raw = if (capture) history else .{}, .seq = seq };
}

pub fn update(
    sc: *Scope,
    l: Layout,
    projected: Array,
    history: Array,
    state: Array,
    w: *const GdpWeights,
    floor: ?f32,
    eps: f32,
    capture: bool,
) !Result {
    const t = shape(projected)[1];
    const flat = gpu.Output{ .shape = &.{ 1, t, l.heads * l.dv }, .dtype = .bfloat16 };
    const epsilon = try sc.scalar(eps);
    if (t <= 4 and l.dv <= 64) {
        const outputs = [_]gpu.Output{
            flat,
            .{ .shape = &l.historyShape(t, capture), .dtype = .bfloat16 },
            .{ .shape = shape(state), .dtype = .float32 },
            .{ .shape = &.{ t, 1, l.heads, l.dv, l.dk }, .dtype = .float32 },
        };
        switch (capture) {
            inline else => |save| {
                const kernel = gpu.Kernel{
                    .name = if (save) "nemochonk_gdp_decode_seq" else "nemochonk_gdp_decode",
                    .body = fused,
                    .header = math ++ "#define GDP_FUSED\n" ++ if (save) "#define GDP_CAPTURE\n" else "",
                    .inputs = &(inputs ++ [_][*:0]const u8{ "initial", "norm", "eps" }),
                    .outputs = if (save) &.{ "out", "history_out", "last", "seq" } else &.{ "out", "history_out", "last" },
                };
                const args = l.args(capture) ++ [_]gpu.Arg{.{ "ROWS", @divExact(l.dv, 8) }};
                const data = try preInputs(sc, projected, history, w, floor);
                const out = try gpu.launchScope(
                    sc,
                    kernel,
                    data ++ [_]Array{ state, w.o_norm_f32, epsilon },
                    outputs[0..kernel.outputs.len].*,
                    .{ 32, 8, l.heads },
                    .{ 32, 8, 1 },
                    &args,
                );
                return resultOf(sc, out[0], out[1], out[2], if (save) out[3] else .{});
            },
        }
    }

    const pre = try prepare(sc, l, projected, history, w, floor, capture);
    const rec = try recur(sc, pre, state, capture);
    const kernel = gpu.Kernel{
        .name = "nemochonk_gdp_gatenorm",
        .body = norm,
        .header = math,
        .inputs = &.{ "y", "projected", "norm", "eps" },
        .outputs = &.{"out"},
    };
    const out = try gpu.launchScope(
        sc,
        kernel,
        .{ rec.y, projected, w.o_norm_f32, epsilon },
        .{flat},
        .{ 32 * t, l.heads, 1 },
        .{ 32, 1, 1 },
        &.{ .{ "DV", l.dv }, .{ "TERMS", l.terms } },
    );
    return resultOf(sc, out[0], pre.history, rec.state, rec.state_seq);
}

fn compatible(value: abi.Array, dims: []const c_int, dtype: mlx.mlx_dtype) bool {
    const x = Array{ .ctx = value.ctx };
    return x.ctx == null or (mlx.mlx_array_dtype(x) == dtype and std.mem.eql(c_int, shape(x), dims));
}

pub fn forward(
    sc: *Scope,
    cfg: *const Config,
    w: *const GdpWeights,
    projected: Array,
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    capture: bool,
    parts: []Array,
    t: c_int,
) !?Array {
    const l = layoutOf(projected, w) orelse return null;
    if (l.heads != cfg.gdp_num_heads or l.dk != cfg.gdp_qk_head_dim or l.dv != cfg.gdp_v_head_dim or
        l.terms != cfg.gdp_num_householder or l.taps != cfg.gdp_conv_kernel)
        return gpu.decline("NemoChonk GDP", "packed weights disagree with configured heads, widths, terms or taps");
    const past = [_]c_int{ 1, l.taps - 1, l.channels() };
    const dims = [_]c_int{ 1, l.heads, l.dv, l.dk };

    // Falling back after the first write would advance an earlier slot twice.
    for (caches) |slot| {
        if (!compatible(ops.state(slot, layer, .conv), &past, .bfloat16))
            return gpu.decline("NemoChonk GDP", "incompatible BF16 convolution history");
        if (!compatible(ops.state(slot, layer, .ssm), &dims, .float32))
            return gpu.decline("NemoChonk GDP", "incompatible F32 recurrent state");
    }
    for (caches, 0..) |slot, i| {
        const start = t * @as(c_int, @intCast(i));
        const rows = if (caches.len == 1) projected else try sc.slice(projected, 1, start, start + t);
        const conv = ops.state(slot, layer, .conv);
        const ssm = ops.state(slot, layer, .ssm);
        const history: Array = if (conv.ctx == null) try sc.zeros(&past, .bfloat16) else .{ .ctx = conv.ctx };
        const state: Array = if (ssm.ctx == null) try sc.zeros(&dims, .float32) else .{ .ctx = ssm.ctx };
        const result = try update(sc, l, rows, history, state, w, cfg.gdp_decay_lower_bound, cfg.rms_norm_eps, capture);
        if (!ops.set_state(slot, layer, .conv, .{ .ctx = result.tail.ctx }).isOk()) return error.CacheOpFailed;
        if (!ops.set_state(slot, layer, .ssm, .{ .ctx = result.state.ctx }).isOk()) return error.CacheOpFailed;
        if (capture) {
            if (!ops.set_state(slot, layer, .conv_input, .{ .ctx = result.raw.ctx }).isOk()) return error.CacheOpFailed;
            if (!ops.set_state(slot, layer, .state_seq, .{ .ctx = result.seq.ctx }).isOk()) return error.CacheOpFailed;
        }
        parts[i] = result.flat;
    }
    return if (caches.len == 1) parts[0] else try sc.concat(parts[0..caches.len], 0);
}

test {
    _ = @import("cuda_test.zig");
}
