//! Sorted affine MoE prefill. The activation quantization is lossy. Weight
//! codes reach the NAX right operand exactly, including centered 8-bit codes.
//! Group scaling and the affine sum correction follow Sushi's affine_int8_nax.
//! The register layout extends qmm_int8's 2-bit plane permutation.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const device = @import("../../../mlx/device.zig");
const source = @import("../../../mlx/kernels.zig").source;
const log = @import("../../util/log.zig");
const nax = @import("gather_qmm_nax.zig");
const A = mlx.mlx_array;

pub const Format = struct {
    bits: u32,
    group: u32,

    pub fn supported(f: Format) bool {
        return (f.group == 64 or f.group == 128) and switch (f.bits) {
            2, 3, 4, 5, 6, 8 => true,
            else => false,
        };
    }
};

pub const Bank = struct {
    w: A,
    scales: A,
    biases: A,
    fmt: Format,

    pub fn affine(b: anytype) ?Bank {
        if (b.qp.mode != .affine) return null;
        return .{ .w = b.w, .scales = b.s, .biases = b.b, .fmt = .{ .bits = b.qp.bits, .group = b.qp.group_size } };
    }

    fn valid(b: Bank, experts: c_int, n: c_int, k: c_int) bool {
        if (!b.fmt.supported()) return false;
        const gs: c_int = @intCast(b.fmt.group);
        if (@rem(k, gs) != 0) return false;
        const scale_shape = [_]c_int{ experts, n, @divExact(k, gs) };
        return matches(b.w, .uint32, &.{ experts, n, @divExact(k, 32) * @as(c_int, @intCast(b.fmt.bits)) }) and
            matches(b.scales, .bfloat16, &scale_shape) and matches(b.biases, .bfloat16, &scale_shape);
    }
};

fn matches(x: A, dt: mlx.mlx_dtype, shape: []const c_int) bool {
    return x.ctx != null and mlx.mlx_array_dtype(x) == dt and std.mem.eql(c_int, mlx.getShape(x), shape);
}

pub const quant_source = source("kernels/moe/gather_qmm_int8_quant.metal");
pub const mm_source = source("kernels/moe/gather_qmm_int8_nax.metal");
pub const mm_header = source("kernels/common/mpp_tensor.metal");
pub const quant_in = [_][*:0]const u8{ "x", "rmap", "wt", "sigtab" };
pub const mm_in = [_][*:0]const u8{ "xq", "xs", "w", "scales", "biases", "tiles", "tile_count" };

const Kernel = enum {
    quant,
    mm,

    var handles: [2]?mlx.mlx_fast_metal_kernel = @splat(null);

    fn get(comptime self: Kernel) !mlx.mlx_fast_metal_kernel {
        const handle = &handles[@backingInt(self)];
        if (handle.*) |k| return k;
        const is_mm = self == .mm;
        const ins: []const [*:0]const u8 = if (is_mm) &mm_in else &quant_in;
        const outs: []const [*:0]const u8 = if (is_mm) &.{"y"} else &.{ "xq", "xs" };
        const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new(if (is_mm) "msv_gather_qmm_int8_nax" else "msv_gather_qmm_int8_quant", iv, ov, if (is_mm) mm_source else quant_source, if (is_mm) mm_header else "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        handle.* = k;
        return k;
    }

    fn apply(comptime self: Kernel, g: *ops.Graph, args: []const A, cfg: mlx.mlx_fast_metal_kernel_config) ![if (self == .mm) 1 else 2]A {
        const iv = mlx.mlx_vector_array_new_data(args.ptr, args.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try self.get(), iv, cfg, g.s));
        var result: [if (self == .mm) 1 else 2]A = undefined;
        for (&result, 0..) |*out, i| out.* = try g.call(mlx.mlx_vector_array_get, .{ ov, i });
        return result;
    }
};

/// Both projections use the same sorted tiles. Eight simdgroups each
/// multiply 16 rows by the same 64-column panel of weights.
pub const bm = 128;
pub const threads = 2 * bm;
pub const gx = 32;

pub fn grid(tiles: c_int, n: c_int) [3]c_int {
    const cols = @divTrunc(n + 63, 64);
    return .{ threads * gx, @divTrunc(tiles + gx - 1, gx) * cols, 1 };
}

pub const pad = 15;

fn config(fmt: Format, dims: [3]c_int, tg: c_int, extra: anytype) !mlx.mlx_fast_metal_kernel_config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, dims[0], dims[1], dims[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(fmt.group)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(fmt.bits)));
    inline for (extra) |arg| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, arg[0], arg[1]));
    return cfg;
}

/// A tile can begin at any row. Its last simdgroup reads through the end of
/// that expert, so the final run needs a full simdgroup's worth of padding.
pub fn quantize(g: *ops.Graph, x: A, rows: A, wt: A, sigtab: A, limit: c_int, fmt: Format) ![2]A {
    const shape = mlx.getShape(x);
    const k = @divExact(shape[2], if (limit < 0) @as(c_int, 1) else 2);
    const m = mlx.getShape(rows)[0] + pad;
    const groups = @divExact(k, @as(c_int, @intCast(fmt.group)));
    const cfg = try config(fmt, .{ groups * 32, m, 1 }, 32, .{.{ "LIMIT", limit }});
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m, groups, 2 }, 3, .float32));
    return Kernel.quant.apply(g, &.{ x, rows, wt, sigtab }, cfg);
}

pub fn gather(g: *ops.Graph, q: [2]A, b: Bank, tiles: nax.Tiles) !A {
    const n = mlx.getShape(b.w)[1];
    const m = mlx.getShape(q[0])[0] - pad;
    const cfg = try config(b.fmt, grid(tiles.max_tiles, n), threads, .{.{ "GX", gx }});
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "FULL", @rem(n, 64) == 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m, 1, n }, 3, .bfloat16));
    return (try Kernel.mm.apply(g, &.{ q[0], q[1], b.w, b.scales, b.biases, tiles.tiles, tiles.count }, cfg))[0];
}

pub fn run(x: A, rows: A, ids: A, wt: A, gu: Bank, down: Bank, limit: c_int, s: mlx.mlx_stream) !A {
    var g = ops.Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const table = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
    const tiles = try nax.scanTiles(ids, mlx.getShape(ids)[0], mlx.getShape(gu.w)[0], bm, s);
    defer tiles.deinit();
    const q = try quantize(&g, x, rows, wt, table, -1, gu.fmt);
    const gate_up = try gather(&g, q, gu, tiles);
    const act = try quantize(&g, gate_up, rows, wt, table, limit, down.fmt);
    return g.escape(try gather(&g, act, down, tiles));
}

pub const min_tokens = 8192;
var logged = false;

fn takes(tokens: c_int, rows: c_int, experts: c_int) bool {
    return experts > 0 and experts <= 2048 and tokens >= min_tokens and @divTrunc(rows, experts) >= 128;
}

/// The two sorted projections, before the caller's unsort and top-k sum.
/// `rows` maps each sorted slot to its source token. `wt` is in sorted order.
pub fn sorted(x: A, rows: A, ids: A, wt: A, gu: Bank, down: Bank, limit: f32, s: mlx.mlx_stream) !?A {
    if (!device.naxAvailable() or device.device().gen != 17 or device.device().dies != 2 or !mlx.streamIsGpu(s) or !(limit >= 0 and limit < 65536 and limit == @floor(limit))) return null;
    if (x.ctx == null or gu.w.ctx == null or ids.ctx == null or rows.ctx == null or wt.ctx == null) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(gu.w);
    const is = mlx.getShape(ids);
    if (xs.len != 3 or ws.len != 3 or is.len != 1 or xs[1] != 1 or xs[2] <= 0 or ws[1] <= 0 or @rem(ws[1], 2) != 0) return null;
    if (!takes(xs[0], is[0], ws[0]) or mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(ids) != .uint32) return null;
    if (!matches(rows, .uint32, is) or !matches(wt, .float32, is)) return null;
    if (!gu.valid(ws[0], ws[1], xs[2]) or !down.valid(ws[0], xs[2], @divExact(ws[1], 2))) return null;
    const y = try run(x, rows, ids, wt, gu, down, @intFromFloat(limit), s);
    if (!logged) {
        logged = true;
        log.info("[gather-int8-nax] sorted MoE engaged (tokens={d} rows={d} experts={d}, gate/up {d}b g{d}, down {d}b g{d})\n", .{ xs[0], is[0], ws[0], gu.fmt.bits, gu.fmt.group, down.fmt.bits, down.fmt.group });
    }
    return y;
}

test "dsv41 int8 routed prefill accepts only the served formats and keeps short rows off" {
    for (1..10) |bits| for ([_]u32{ 32, 64, 128, 256 }) |group| {
        const f = Format{ .bits = @intCast(bits), .group = group };
        try std.testing.expectEqual(bits >= 2 and bits <= 8 and bits != 7 and (group == 64 or group == 128), f.supported());
    };
    for ([_]c_int{ 1, 6, 128, 596, 1024, 8191 }) |m| try std.testing.expect(!takes(m, m * 6, 384));
    try std.testing.expect(takes(8192, 49152, 384));
}
