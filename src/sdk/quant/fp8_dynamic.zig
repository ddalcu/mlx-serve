//! Dynamic E4M3FN decode on a whole 128 x 128 scale grid.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const plan = @import("fp8_block128_gemv.zig");
const Array = mlx.mlx_array;
const grid128 = @import("fp8_block128_claim.zig").grid128;
const block = @import("fp8_block128.zig");
const source = @import("../../mlx/kernels.zig").source;
pub const quant_source = source("kernels/linear/fp8_dynamic_quant.metal");
pub const gemv_source = source("kernels/linear/fp8_dynamic_gemv.metal");
pub const header = block.header ++ "\n#define kernel kernel, max_total_threads_per_threadgroup(128)\n";
pub const gemv_inputs: []const [*:0]const u8 = &.{ "x", "w", "sc", "up", "us", "ids", "order" };
var quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub const Weight = struct {
    codes: Array,
    grid: Array,

    pub fn deinit(w: Weight) void {
        _ = mlx.mlx_array_free(w.codes);
        _ = mlx.mlx_array_free(w.grid);
    }

    fn shape(w: Weight) !plan.Grid {
        return grid128(w.codes, w.grid) orelse error.InvalidFp8Grid;
    }
};

pub fn claims(w: Array, sc: Array) bool {
    return grid128(w, sc) != null;
}

/// Flatten [rows,top] once. Both projections write in original slot order for the later rank sum.
pub const Routes = struct {
    ids: Array,
    order: Array,
    rows: c_int,
    top: c_int,

    pub fn init(ids: Array, s: mlx.mlx_stream) !Routes {
        const sh = mlx.getShape(ids);
        if (mlx.mlx_array_dtype(ids) != .uint32 or sh.len != 2 or sh[0] < 1 or sh[0] > 16 or sh[1] < 1 or sh[1] > 8) return error.InvalidFp8Routes;
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, ids, &.{sh[0] * sh[1]}, 1, s));
        var order = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(order);
        try mlx.check(mlx.mlx_argsort_axis(&order, flat, 0, s));
        return .{ .ids = flat, .order = order, .rows = sh[0], .top = sh[1] };
    }
    pub fn deinit(r: Routes) void {
        _ = mlx.mlx_array_free(r.ids);
        _ = mlx.mlx_array_free(r.order);
    }
};

fn config(l: plan.Launch, shape: []const c_int, dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, shape.ptr, shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, l.grid[0], l.grid[1], l.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, l.tg[0], l.tg[1], l.tg[2]));
    return c;
}

/// [rows,K] BF16 to [rows,K/128,33] packed words including the F32 scale. Down has one row per slot.
pub fn quantize(x: Array, s: mlx.mlx_stream) !Array {
    if (!mlx.streamIsGpu(s)) return error.Fp8DynamicNeedsMetal;
    const sh = mlx.getShape(x);
    if (mlx.mlx_array_dtype(x) != .bfloat16 or sh.len != 2 or sh[0] < 1 or sh[0] > 128 or sh[1] <= 0 or @rem(sh[1], 128) != 0) return error.InvalidFp8Input;
    const blocks = @divExact(sh[1], 128);
    const c = try config(plan.launch(.{ .r = 1, .rg = 1 }, sh[0] * blocks), &.{ sh[0], blocks, 33 }, .uint32);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const k = try block.kernel(&quant_kernel, "fp8_dynamic_quant", &.{"x"}, "y", quant_source, header);
    return block.applyKernel(k, c, &.{x}, s);
}

pub fn tile(rows: c_int, top: c_int, limit: c_int) c_int {
    return if (top > 0 or limit > 0) 1 else @min(rows, 4);
}

/// A positive limit fuses two first projections into BF16 clamped SwiGLU. Routed down returns unweighted F32 slots.
pub fn project(x: Array, w: Weight, up: ?Weight, routes: ?Routes, limit: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !Array {
    if (!mlx.streamIsGpu(s)) return error.Fp8DynamicNeedsMetal;
    const g = try w.shape();
    const xs = mlx.getShape(x);
    if (mlx.mlx_array_dtype(x) != .uint32 or xs.len != 3 or xs[2] != 33 or xs[1] != @divExact(g.k, 128)) return error.InvalidFp8Input;
    if ((g.experts != null) != (routes != null) or (dt != .float32 and dt != .bfloat16)) return error.InvalidFp8Projection;
    const rows = if (routes) |r| r.rows else xs[0];
    const top = if (routes) |r| r.top else 0;
    const jobs = rows * @max(1, top);
    if (rows < 1 or rows > 16 or xs[0] != (if (up != null) rows else jobs)) return error.InvalidFp8Rows;
    if (up) |u| {
        if (limit <= 0 or dt != .bfloat16 or !std.meta.eql(g, try u.shape())) return error.InvalidFp8Pair;
    } else if (limit != 0 or (routes != null and dt != .float32)) return error.InvalidFp8Projection;
    const width = tile(rows, top, limit);
    var l = plan.launch(.{ .r = 1, .rg = 4 }, g.n);
    l.grid[2] = @divTrunc(jobs + width - 1, width);
    const c = try config(l, &.{ jobs, g.n }, dt);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    inline for (.{ .{ "TILE", width }, .{ "ROUTES", top }, .{ "LIMIT", limit } }) |arg|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, arg[0], arg[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    const k = try block.kernel(&gemv_kernel, "fp8_dynamic_gemv", gemv_inputs, "y", gemv_source, header);
    const u = up orelse w;
    return block.applyKernel(k, c, &.{ x, w.codes, w.grid, u.codes, u.grid, if (routes) |r| r.ids else x, if (routes) |r| r.order else x }, s);
}

pub fn linear(x: Array, w: Array, sc: Array, s: mlx.mlx_stream) anyerror!Array {
    const xs = mlx.getShape(x);
    if (xs.len == 0 or xs.len > 8) return error.InvalidFp8Input;
    const weight = Weight{ .codes = w, .grid = sc };
    const g = try weight.shape();
    if (g.experts != null or xs[xs.len - 1] != g.k) return error.InvalidFp8Projection;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(g.k));
    if (rows < 1 or rows > 16) return error.InvalidFp8Rows;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &.{ @intCast(rows), g.k }, 2, s));
    const q = try quantize(flat, s);
    defer _ = mlx.mlx_array_free(q);
    const y = try project(q, weight, null, null, 0, .bfloat16, s);
    if (xs.len == 2) return y;
    defer _ = mlx.mlx_array_free(y);
    var shape: [8]c_int = undefined;
    @memcpy(shape[0..xs.len], xs);
    shape[xs.len - 1] = g.n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y, &shape, xs.len, s));
    return out;
}

const t = std.testing;

test {
    _ = @import("fp8_dynamic_ref.zig");
}

test "fp8 dynamic: decode widths 1..16, repeated and disjoint expert slots, dense and rank partials" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const ref = @import("fp8_dynamic_ref.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const n = 256;
    const e = 4;
    var prng = std.Random.DefaultPrng.init(797);
    const rng = prng.random();
    var x: [16 * n]u16 = undefined;
    for (&x) |*v| v.* = plan.f32ToBf16(rng.floatNorm(f32));
    for ([_]f32{ 448, -0.0, 1.0625, 1.1875, 0x1p-10, -0x3p-10 }, 0..) |v, i| x[i] = plan.f32ToBf16(v);
    @memset(x[128..256], 0);
    var w: [e * n * n]u8 = undefined;
    for (&w) |*v| v.* = rng.uintLessThan(u8, 127) | (rng.int(u8) & 128);
    // Isolate every finite weight code, including the ones that widen from subnormal halves.
    @memset(x[n .. 2 * n], 0);
    x[n] = plan.f32ToBf16(448);
    for (0..256) |i| w[i * n] = if (i & 127 == 127) 0 else @intCast(i);
    var scales: [e * 4]f32 = undefined;
    for (&scales) |*v| v.* = 0.001 + 0.01 * rng.float(f32);
    const bank = Weight{ .codes = mlx.mlx_array_new_data(&w, &.{ e, n, n }, 3, .uint8), .grid = mlx.mlx_array_new_data(&scales, &.{ e, 2, 2 }, 3, .float32) };
    defer bank.deinit();
    const dense = Weight{ .codes = mlx.mlx_array_new_data(&w, &.{ n, n }, 2, .uint8), .grid = mlx.mlx_array_new_data(&scales, &.{ 2, 2 }, 2, .float32) };
    defer dense.deinit();
    try t.expect(claims(bank.codes, bank.grid) and claims(dense.codes, dense.grid));
    try t.expect(!claims(bank.codes, dense.grid) and !claims(bank.codes, bank.codes));
    try t.expect(!block.isBlockScaled(dense.codes, dense.grid));
    const uw = try t.allocator.alloc(u8, w.len);
    defer t.allocator.free(uw);
    for (uw) |*v| v.* = rng.uintLessThan(u8, 127) | (rng.int(u8) & 128);
    var us: [e * 4]f32 = undefined;
    for (&us) |*v| v.* = 0.001 + 0.004 * rng.float(f32);
    const up = Weight{ .codes = mlx.mlx_array_new_data(uw.ptr, &.{ e, n, n }, 3, .uint8), .grid = mlx.mlx_array_new_data(&us, &.{ e, 2, 2 }, 3, .float32) };
    defer up.deinit();
    var ids: [32]u32 = undefined;
    for (&ids, 0..) |*v, i| v.* = ([_]u32{ 3, 1, 0, 2, 1, 3, 2, 3 })[i % 8];
    var q: [16 * n]u8 = undefined;
    var sx: [32]f32 = undefined;
    try ref.quantize(&x, &q, &sx);
    var previous: [32 * n]f32 = undefined;
    var first: [16 * n]f32 = undefined;
    for (1..17) |m| {
        const input = mlx.mlx_array_new_data(&x, &.{ @intCast(m), n }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(input);
        const route = mlx.mlx_array_new_data(&ids, &.{ @intCast(m), 2 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(route);
        const routes = try Routes.init(route, s);
        defer routes.deinit();
        const quant = try quantize(input, s);
        defer _ = mlx.mlx_array_free(quant);
        try mlx.check(mlx.mlx_array_eval(quant));
        const words = mlx.mlx_array_data_uint32(quant).?;
        for (0..m * 2) |b| {
            try t.expectEqualSlices(u8, q[b * 128 ..][0..128], std.mem.sliceAsBytes(words[b * 33 ..][0..32]));
            try t.expectEqual(@as(u32, @bitCast(sx[b])), words[b * 33 + 32]);
        }
        const partial = try project(quant, dense, null, null, 0, .float32, s);
        defer _ = mlx.mlx_array_free(partial);
        const whole = (try @import("foreign.zig").linear(input, dense.codes, dense.grid, s)) orelse return error.UnclaimedFp8Grid;
        defer _ = mlx.mlx_array_free(whole);
        const mid = try project(quant, bank, up, routes, 10, .bfloat16, s);
        defer _ = mlx.mlx_array_free(mid);
        const down_x = try quantize(mid, s);
        defer _ = mlx.mlx_array_free(down_x);
        const down = try project(down_x, bank, null, routes, 0, .float32, s);
        defer _ = mlx.mlx_array_free(down);
        for ([_]Array{ partial, whole, mid, down }) |y| try mlx.check(mlx.mlx_array_eval(y));
        const got = mlx.mlx_array_data_float32(partial).?;
        const rounded = mlx.mlx_array_data_bfloat16(whole).?;
        const h = mlx.mlx_array_data_bfloat16(mid).?;
        const d = mlx.mlx_array_data_float32(down).?;
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(previous[0 .. (m - 1) * 2 * n]), std.mem.sliceAsBytes(d[0 .. (m - 1) * 2 * n]));
        @memcpy(previous[0 .. m * 2 * n], d[0 .. m * 2 * n]);
        const r = m - 1;
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(first[0 .. r * n]), std.mem.sliceAsBytes(got[0 .. r * n]));
        @memcpy(first[r * n ..][0..n], got[r * n ..][0..n]);
        const qr = q[r * n ..][0..n];
        const sr = sx[2 * r ..][0..2];
        for (0..n) |j| {
            const v = ref.dot(qr, w[j * n ..][0..n], sr, scales[j / 128 * 2 ..][0..2]);
            try t.expectEqual(v, got[r * n + j]);
            try t.expectEqual(plan.f32ToBf16(v), rounded[r * n + j]);
        }
        for (2 * r..2 * m) |slot| {
            var hq: [n]u8 = undefined;
            var hs: [2]f32 = undefined;
            try ref.quantize(h[slot * n ..][0..n], &hq, &hs);
            for (0..n) |j| {
                const row = ids[slot] * n + j;
                const wr = w[row * n ..][0..n];
                const at = row / 128 * 2;
                const sw = scales[at..][0..2];
                const gate = ref.dot(qr, wr, sr, sw);
                const u = ref.dot(qr, uw[row * n ..][0..n], sr, us[at..][0..2]);
                const want = ref.swiglu(gate, u, 10);
                const actual = plan.bf16ToF32(h[slot * n + j]);
                try t.expect(@abs(actual - want) <= 0.016 * @abs(want) + 0x1p-120);
                try t.expectEqual(ref.dot(&hq, wr, &hs, sw), d[slot * n + j]);
            }
        }
    }
}
