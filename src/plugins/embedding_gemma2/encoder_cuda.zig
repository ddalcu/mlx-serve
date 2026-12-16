const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const compiled = @import("../gemma3/compiled.zig");
const Array = ops.Array;
const Graph = ops.Graph;

const source = @import("../../mlx/kernels.zig").source;
const log = @import("../../sdk/util/log.zig");

var geglu_kernel: ?mlx.mlx_fast_cuda_kernel = null;
var residual_kernel: ?mlx.mlx_fast_cuda_kernel = null;
var rope_kernel: ?mlx.mlx_fast_cuda_kernel = null;

// Blackwell sm_12x: the RTX 5060 Ti (sm_120) gains as GB10 (sm_121) does, +11% at 64x243 tokens with bit-equal vectors.
pub fn supported(s: mlx.mlx_stream) bool {
    return mlx.cudaAvailable() and mlx.streamOnGpuDevice(s) and mlx.cudaComputeCapability(.major) == 12;
}

// On short batches MLX's own norms are faster, including the separate adds and rotations.
pub const min_norm_rows = 8192;

/// Run each CUDA specialization at load and return the MLP's GeGLU table.
pub fn warmKernels(c: *const compiled.Compiled, embed: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, c.s);
    defer g.deinit();
    // MLX fuses the gate's cubic with its add in GeGLU but separates them in GELU.
    // Tabulate the MLP's closure with an identity multiplier to preserve its rounding.
    const bits = try g.astype(try g.arange(0, 65536, 1, .int32), .uint16);
    const gate = try g.call(mlx.mlx_view, .{ bits, mlx.mlx_dtype.bfloat16 });
    const up = try g.ones(&.{65536}, .bfloat16);
    const table = try g.adopt(try compiled.apply(c.geglu, &.{ gate, up }));

    // The short path also needs MLX's embedding gather and the strided per-layer product.
    const dense = try g.ones(&.{ 1, 2, 2048 }, .bfloat16);
    const x = try g.take(embed, try g.zeros(&.{ 1, 2 }, .int32), 0);
    const ple = try g.sliceAxis(try g.ones(&.{ 1, 2, 24 * 512 }, .bfloat16), 2, 0, 512);
    try ops.evalMany(&.{
        try product(&g, dense, dense, table) orelse return error.KernelDeclined,
        try product(&g, x, ple, try c.geluTable(.bfloat16)) orelse return error.KernelDeclined,
    });

    const eps = try g.scalar(1e-6, .float32);
    const h = try g.ones(&.{ 1, min_norm_rows, 512 }, .bfloat16);
    const w = try g.ones(&.{512}, .bfloat16);
    const scale = try g.ones(&.{1}, .bfloat16);
    for ([_]bool{ false, true }) |has_scale| {
        try ops.eval(try residual(&g, h, h, w, eps, scale, has_scale) orelse return error.KernelDeclined);
    }
    for ([_]c_int{ 256, 512 }) |hd| {
        const base: f32 = if (hd == 256) 10000 else 1000000;
        const kv: c_int = if (hd == 256) 2 else 1;
        for ([_]c_int{ 4, kv }) |heads| {
            var tmp = g.scope();
            defer tmp.deinit();
            const qk = try tmp.ones(&.{ 1, min_norm_rows, heads, hd }, .bfloat16);
            const norm = try tmp.ones(&.{hd}, .bfloat16);
            try ops.eval(try normRope(&tmp, qk, norm, eps, base) orelse return error.KernelDeclined);
        }
    }
    return g.escape(table);
}

pub fn product(g: *Graph, gate: Array, up: Array, table: Array) !?Array {
    if (table.ctx == null or ops.dtype(table) != .bfloat16 or mlx.mlx_array_size(table) != 65536) return null;
    if (ops.dtype(gate) != .bfloat16 or ops.dtype(up) != .bfloat16) return null;
    const sh = ops.shape(gate);
    if (sh.len != 3 or !std.mem.eql(c_int, sh, ops.shape(up))) return null;
    if ((sh[2] != 2048 and sh[2] != 512) or sh[0] <= 0 or sh[0] > 65535 or sh[1] <= 0 or sh[1] > 65535) return null;
    return try launch(g, &geglu_kernel, "geglu", &.{ "gate", "up", "lut" }, &.{ gate, up, table }, sh, .{ sh[2], sh[1], sh[0] }, null);
}

fn normGrid(x: Array, w: Array, d: c_int) ?[3]c_int {
    if (ops.dtype(x) != .bfloat16 or ops.dtype(w) != .bfloat16 or !std.mem.eql(c_int, ops.shape(w), &.{d})) return null;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(d));
    if (rows == 0 or rows > std.math.maxInt(c_int) / 32 - 8) return null;
    return .{ @intCast((rows + 7) / 8 * 256), 1, 1 };
}

pub fn residual(g: *Graph, h: Array, x: Array, w: Array, eps: Array, scale: Array, has_scale: bool) !?Array {
    const sh = ops.shape(x);
    if (sh.len != 3 or sh[2] != 512 or ops.dtype(h) != .bfloat16 or !std.mem.eql(c_int, sh, ops.shape(h))) return null;
    if (scale.ctx == null or ops.dtype(scale) != .bfloat16 or !std.mem.eql(c_int, ops.shape(scale), &.{1})) return null;
    const grid = normGrid(x, w, 512) orelse return null;
    return try launch(g, &residual_kernel, "residual", &.{ "x", "w", "eps", "h", "scale" }, &.{ x, w, eps, h, scale }, sh, grid, has_scale);
}

pub fn normRope(g: *Graph, x: Array, w: Array, eps: Array, base: f32) !?Array {
    const sh = ops.shape(x);
    if (sh.len != 4 or !((sh[3] == 256 and base == 10000) or (sh[3] == 512 and base == 1000000))) return null;
    const grid = normGrid(x, w, sh[3]) orelse return null;
    const freq = try g.scalar(std.math.log2(base), .float32);
    return try launch(g, &rope_kernel, "rope", &.{ "x", "w", "eps", "freq" }, &.{ x, w, eps, freq }, sh, grid, null);
}

fn launch(g: *Graph, slot: *?mlx.mlx_fast_cuda_kernel, comptime name: []const u8, names: []const [*:0]const u8, values: []const Array, sh: []const c_int, grid: [3]c_int, has_scale: ?bool) !Array {
    if (slot.* == null) {
        const ins = mlx.mlx_vector_string_new_data(names.ptr, names.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&.{"y"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const path = "plugins/embedding_gemma2/kernels/";
        const norm = comptime !std.mem.eql(u8, name, "geglu");
        const k = mlx.mlx_fast_cuda_kernel_new("msv_eg2_" ++ name, ins, outs, source(path ++ name ++ ".cu"), if (norm) source(path ++ "rms.cu") else "", norm, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        slot.* = k;
        log.info("[embedding_gemma2] CUDA " ++ name ++ " engaged\n", .{});
    }
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(cfg);
    if (has_scale) |scaled| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "has_scale", @intFromBool(scaled)));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const inputs = mlx.mlx_vector_array_new_data(values.ptr, values.len);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, slot.*.?, inputs, cfg, g.s));
    return try g.call(mlx.mlx_vector_array_get, .{ outputs, 0 });
}

const parity = @import("../../sdk/testing/parity.zig");

// Cover the cutoff, every final-block occupancy (eight rows per block) and the padded token budget.
const batches = [_][2]c_int{
    .{ 1, 1 },    .{ 16, 230 }, .{ 32, 230 }, .{ 1, 8191 }, .{ 1, 8192 }, .{ 32, 256 },
    .{ 3, 2731 }, .{ 2, 4097 }, .{ 5, 1639 }, .{ 4, 2049 }, .{ 7, 1171 }, .{ 2, 4099 },
    .{ 3, 2733 }, .{ 40, 230 }, .{ 64, 230 }, .{ 32, 512 }, .{ 64, 512 },
};

test "embedding_gemma2_cuda: load warms the kernels and both gate products match MLX for every bf16 pattern and padded batches" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!supported(s)) return error.SkipZigTest;
    var c: compiled.Compiled = undefined;
    c.init(s, 0);
    defer c.deinit();
    var weights = Graph.init(std.testing.allocator, s);
    defer weights.deinit();
    const mlp = try warmKernels(&c, try weights.ones(&.{ 2, 512 }, .bfloat16));
    defer _ = mlx.mlx_array_free(mlp);
    try std.testing.expect(mlx.arrayIsAvailable(mlp));
    try std.testing.expect(geglu_kernel != null and residual_kernel != null and rope_kernel != null);
    var prng = std.Random.DefaultPrng.init(0x9e91);
    inline for ([_]c_int{ 2048, 512 }) |width| {
        const table = if (width == 512) try c.geluTable(.bfloat16) else mlp;
        const stride = if (width == 512) width * 24 else width;
        for ([_][2]c_int{.{ 2, @divExact(32768, width) }} ++ batches) |bt| {
            var g = Graph.init(std.testing.allocator, s);
            defer g.deinit();
            const sh = [_]c_int{ bt[0], bt[1], width };
            const gate = if (bt[0] * bt[1] * width == 65536) blk: {
                const bits = try g.astype(try g.arange(0, 65536, 1, .int32), .uint16);
                break :blk try g.reshape(try g.call(mlx.mlx_view, .{ bits, mlx.mlx_dtype.bfloat16 }), &sh);
            } else try g.adopt(try parity.testRandUniformBf16(prng.random(), &sh, -4, 4, s));
            const x = try g.adopt(try parity.testRandUniformBf16(prng.random(), &.{ bt[0], bt[1], stride }, -2, 2, s));
            const up = try g.sliceAxis(x, 2, stride - width, stride);
            const want = if (width == 512) try g.mul(try g.adopt(try c.geluOf(gate)), up) else try g.adopt(try compiled.apply(c.geglu, &.{ gate, up }));
            const got = try product(&g, gate, up, table) orelse return error.KernelDeclined;
            try std.testing.expect(try parity.bf16BitEqual(want, got, s));
        }
    }
}

// Repeat a partial last block with every vector load offset by one bf16.
const norm_batches = batches ++ [_][2]c_int{.{ 1, 8193 }};

fn normInput(g: *Graph, rnd: std.Random, sh: []const c_int, bound: f32, unaligned: bool) !Array {
    if (!unaligned) return g.adopt(try parity.testRandUniformBf16(rnd, sh, -bound, bound, g.s));
    var n: c_int = 1;
    for (sh) |dim| n *= dim;
    const buf = try g.adopt(try parity.testRandUniformBf16(rnd, &.{n + 1}, -bound, bound, g.s));
    return g.reshape(try g.sliceAxis(buf, 0, 1, n + 1), sh);
}

test "embedding_gemma2_cuda: post-norm, residual and optional layer scale are bit-identical to MLX" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!supported(s)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0x5ca1e);
    for (norm_batches, 0..) |bt, i| {
        var g = Graph.init(std.testing.allocator, s);
        defer g.deinit();
        const sh = [_]c_int{ bt[0], bt[1], 512 };
        const unaligned = i == batches.len;
        const x = try normInput(&g, prng.random(), &sh, 2, unaligned);
        const h = try normInput(&g, prng.random(), &sh, 1, unaligned);
        const w = try normInput(&g, prng.random(), &.{512}, 3, unaligned);
        const eps = try g.scalar(1e-6, .float32);
        const sum = try g.add(h, try g.rmsNorm(x, w, 1e-6));
        const scale = try g.full(&.{1}, try g.scalar(0.91, .bfloat16), .bfloat16);
        for ([_]bool{ false, true }) |has_scale| {
            const want = if (has_scale) try g.mul(sum, scale) else sum;
            const got = try residual(&g, h, x, w, eps, scale, has_scale) orelse return error.KernelDeclined;
            try std.testing.expect(try parity.bf16BitEqual(want, got, s));
        }
    }
}

test "embedding_gemma2_cuda: normalized rotary heads match MLX bits on sliding and full layers" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!supported(s)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0x49ea);
    for ([_]c_int{ 256, 512 }) |hd| {
        const base: f32 = if (hd == 256) 10000 else 1000000;
        const kv: c_int = if (hd == 256) 2 else 1;
        for ([_]c_int{ 4, kv }) |heads| for (norm_batches, 0..) |bt, i| {
            var g = Graph.init(std.testing.allocator, s);
            defer g.deinit();
            const sh = [_]c_int{ bt[0], bt[1], heads, hd };
            const unaligned = i == batches.len;
            const x = try normInput(&g, prng.random(), &sh, 2, unaligned);
            const w = try normInput(&g, prng.random(), &.{hd}, 3, unaligned);
            const eps = try g.scalar(1e-6, .float32);
            const perm = [_]c_int{ 0, 2, 1, 3 };
            const want = try g.rope(try g.transpose(try g.rmsNorm(x, w, 1e-6), &perm), hd, base, 0);
            const got = try normRope(&g, x, w, eps, base) orelse return error.KernelDeclined;
            try std.testing.expect(try parity.bf16BitEqual(want, try g.transpose(got, &perm), s));
        };
    }
}
