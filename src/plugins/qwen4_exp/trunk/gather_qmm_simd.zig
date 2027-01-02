//! M4 Max sorted affine4 prefill. Gate/up reads tokens through the row map;
//! down consumes those activations in expert order with the same tiles.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const Bank = @import("../../../sdk/blocks/moe/moe_affine4.zig").Bank;
const gather = @import("../../../sdk/blocks/moe/gather_qmm_nax.zig");
const A = mlx.mlx_array;
const log = @import("../../../sdk/util/log.zig");
const quant = @import("../../../sdk/quant/params.zig");
const gguf = @import("../../../sdk/quant/gguf/kernels.zig");

pub const source = @import("../../../mlx/kernels.zig").source("plugins/qwen4_exp/kernels/gather_qmm_simd.metal");
pub const inputs = [_][*:0]const u8{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "sig", "rmap" };
pub const bm = 32;
const max_rows = 65536;
const max_tokens = 8192;
pub const Pair = struct { up: Bank, sig: A, rmap: A };
var kernel: ?mlx.mlx_fast_metal_kernel = null;

fn matches(x: A, dt: mlx.mlx_dtype, shape: []const c_int) bool {
    return x.ctx != null and mlx.mlx_array_dtype(x) == dt and std.mem.eql(c_int, mlx.getShape(x), shape);
}

fn supportsBank(bank: Bank, qp: quant.QuantParams) bool {
    const Once = struct {
        var logged: struct {
            dense: std.EnumSet(mlx.mlx_dtype) = .empty,
            raw: std.StaticBitSet(std.enums.directEnumArrayLen(gguf.GgmlType, 64)) = .empty,
            groups: std.EnumArray(quant.QuantMode, [9]std.StaticBitSet(129)) = .initFill(@splat(.empty)),
        } = .{};
    };
    // Dense banks and raw ggml blocks inherit the model's bit count in QuantParams.
    if (bank.w.ctx == null) return false;
    if (bank.s.ctx == null) {
        const dt = mlx.mlx_array_dtype(bank.w);
        if (!Once.logged.dense.contains(dt)) log.info("[moe] SIMD prefill declined {s}\n", .{if (dt == .bfloat16) "bf16" else @tagName(dt)});
        Once.logged.dense.insert(dt);
    } else if (gguf.infoOf(bank.w, bank.s)) |info| {
        if (std.enums.tagName(gguf.GgmlType, info.ty)) |name| {
            const i = @backingInt(info.ty);
            if (!Once.logged.raw.isSet(i)) log.info("[moe] SIMD prefill declined gguf {s}\n", .{name});
            Once.logged.raw.set(i);
        }
    } else {
        if (qp.mode == .affine and qp.bits == 4 and qp.group_size == 64) return true;
        if (qp.bits <= 8 and qp.group_size <= 128) {
            const seen = &Once.logged.groups.getPtr(qp.mode)[qp.bits];
            if (seen.isSet(qp.group_size)) return false;
            seen.set(qp.group_size);
        }
        log.info("[moe] SIMD prefill declined {s} {d}-bit g{d}\n", .{ @tagName(qp.mode), qp.bits, qp.group_size });
    }
    return false;
}

pub fn projectionFits(rows: usize, experts: usize, k: usize, n: usize) bool {
    if (experts == 0 or experts > gather.max_experts) return false;
    if (rows == 0 or rows > max_rows or k == 0 or k % 64 != 0 or n == 0 or n % 32 != 0) return false;
    // The kernel indexes both the expert matrices and the routed rows in uint.
    const limit = std.math.maxInt(u32);
    return k <= limit / experts / n and @max(k, n) <= limit / rows;
}

fn bankMatches(b: Bank, e: c_int, k: c_int, n: c_int) bool {
    const g = [_]c_int{ e, n, @divExact(k, 64) };
    return matches(b.w, .uint32, &.{ e, n, @divExact(k, 8) }) and matches(b.s, .bfloat16, &g) and matches(b.b, .bfloat16, &g);
}

pub fn banksMatch(gate: Bank, up: Bank, down: Bank, rows: c_int, experts: c_int, hidden: c_int) bool {
    if (gate.w.ctx == null or rows <= 0 or experts <= 0 or hidden <= 0) return false;
    const w = mlx.getShape(gate.w);
    if (w.len != 3 or w[1] <= 0) return false;
    const inter = w[1];
    if (!projectionFits(@intCast(rows), @intCast(experts), @intCast(hidden), @intCast(inter)) or
        !projectionFits(@intCast(rows), @intCast(experts), @intCast(inter), @intCast(hidden))) return false;
    return bankMatches(gate, experts, hidden, inter) and bankMatches(up, experts, hidden, inter) and
        bankMatches(down, experts, inter, hidden);
}

pub fn supportsWeights(mw: *const @import("../../../sdk/blocks/moe/weights.zig").MoeMlpWeights, layouts: [3]quant.QuantParams, rows: c_int, experts: c_int, hidden: c_int) bool {
    const banks = [_]Bank{
        .{ .w = mw.switch_gate_w, .s = mw.switch_gate_s, .b = mw.switch_gate_b },
        .{ .w = mw.switch_up_w, .s = mw.switch_up_s, .b = mw.switch_up_b },
        .{ .w = mw.switch_down_w, .s = mw.switch_down_s, .b = mw.switch_down_b },
    };
    var supported = true;
    for (banks, layouts) |bank, qp| {
        if (!supportsBank(bank, qp)) supported = false;
    }
    // The launch binds one-expert views, so check the full banks before scanning expert IDs.
    if (!supported or mw.bank_views == null or mw.gate_expert_scale.ctx != null or mw.up_expert_scale.ctx != null) return false;
    return banksMatch(banks[0], banks[1], banks[2], rows, experts, hidden);
}

pub fn supportsInputs(s: mlx.mlx_stream, tokens: c_int, top_k: c_int, x: A, ids: A, rmap: A) bool {
    if (tokens < 128 or tokens > max_tokens or !mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s)) return false;
    if (!device.device().isG16s() or @import("../../../sdk/blocks/linear/prefill_dq_gemm.zig").f16PrefillEnabled()) return false;
    if (top_k <= 0 or top_k > @divTrunc(max_rows, tokens) or x.ctx == null or mlx.mlx_array_dtype(x) != .bfloat16) return false;
    const xs = mlx.getShape(x);
    const rows = tokens * top_k;
    return xs.len == 2 and xs[0] == tokens and xs[1] > 0 and @rem(xs[1], 64) == 0 and
        matches(ids, .uint32, &.{rows}) and (matches(rmap, .uint32, &.{rows}) or matches(rmap, .int64, &.{rows}));
}

pub fn project(s: mlx.mlx_stream, x: A, bank: Bank, pair: ?Pair, tiles: gather.Tiles, rows: c_int) !A {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s) or !device.device().isG16s()) return error.UnsupportedDevice;
    const ws = mlx.getShape(bank.w);
    if (rows <= 0 or ws.len != 3 or ws[0] <= 0 or ws[2] <= 0 or ws[1] <= 0 or
        !projectionFits(@intCast(rows), @intCast(ws[0]), @as(usize, @intCast(ws[2])) * 8, @intCast(ws[1]))) return error.UnsupportedShape;
    if (kernel == null) {
        const ins = mlx.mlx_vector_string_new_data(&inputs, inputs.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&.{"y"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_metal_kernel_new("msv_gqmm_simd", ins, outs, source, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        kernel = k;
        log.info("[moe] SIMD tiled prefill engaged (assignments={d})\n", .{rows});
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const n = ws[1];
    const threads: c_int = if (pair != null) 64 else 32;
    const shape = [_]c_int{ rows, 1, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, if (pair != null) &.{ rows, n } else &shape, if (pair != null) 2 else 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, threads, @divExact(n, 32), tiles.max_tiles));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ws[2] * 8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "GU", pair != null));

    // Down specializes away the second bank, sigmoid table and row map.
    var p = pair orelse Pair{ .up = bank, .sig = bank.b, .rmap = tiles.tiles };
    var map: A = .{};
    defer if (map.ctx != null) {
        _ = mlx.mlx_array_free(map);
    };
    if (pair != null and mlx.mlx_array_dtype(p.rmap) == .int64) {
        map = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&map, p.rmap, .uint32, s));
        p.rmap = map;
    }
    const args = [_]A{ x, bank.w, bank.s, bank.b, p.up.w, p.up.s, p.up.b, tiles.tiles, tiles.count, p.sig, p.rmap };
    return gather.applyOne(kernel.?, &args, cfg, s);
}
