//! `silu(gate) * up` over a joined gate|up projection in one CUDA kernel (MLX's op chain runs three passes), its
//! output rows optionally padded (the model's `Shared.row_pad`) so the down projection reads a non-power-of-two
//! stride. On the measured GPU only (`embed_device`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const embed_device = @import("../embed_device.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;

const SOURCE = kernelSource("kernels/mlp/swiglu_rows.cu");

var kernel: ?mlx.mlx_fast_cuda_kernel = null;
var logged = false;

fn free(a: mlx.mlx_array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

var silu_tables: [2][2]?mlx.mlx_array = @splat(@splat(null));

/// Both CUDA kernels can look up the first product too, with MLX rounding each op in the gate dtype.
pub fn siluTable(s: mlx.mlx_stream, dt: mlx.mlx_dtype) !mlx.mlx_array {
    const act = @import("fused_activations.zig");
    const index: usize = switch (dt) {
        .bfloat16 => 0,
        .float16 => 1,
        else => return error.UnsupportedSwigluDtype,
    };
    const slot = &silu_tables[@intFromBool(mlx.streamOnGpuDevice(s))][index];
    if (slot.*) |t| return t;
    const sig = try act.sigmoidTableFor(s, dt);
    const gate = try act.all16BitPatterns(s, dt, std.heap.c_allocator);
    defer free(gate);
    var table = mlx.mlx_array_new();
    errdefer free(table);
    try mlx.check(mlx.mlx_multiply(&table, gate, sig, s));
    try mlx.check(mlx.mlx_array_eval(table));
    slot.* = table;
    return table;
}

/// How `both` holds gate and up: gate's columns then up's, or in blocks of 8 (`gemm_bf16_cuda.interleaveGateUp`).
pub const Layout = enum(c_int) { halves = 0, interleave8 = 1 };

/// `both` `[..., 2F]` bf16/f16 (gate and up in `layout`) → `[..., F]`, a view of `[rows, F + pad]` rows when `pad` > 0.
/// Null off CUDA, or for a shape the kernel does not take (F not a multiple of 8, a non-contiguous input).
pub fn joined(s: mlx.mlx_stream, both: mlx.mlx_array, pad: c_int, layout: Layout) !?mlx.mlx_array {
    if (!embed_device.measured(s)) return null;
    const dt = mlx.mlx_array_dtype(both);
    if (dt != .bfloat16 and dt != .float16) return null;
    const sh = mlx.getShape(both);
    if (sh.len == 0 or sh.len > 4) return null;
    const two_f = sh[sh.len - 1];
    if (two_f <= 0 or @rem(two_f, 16) != 0 or pad < 0 or @rem(pad, 8) != 0) return null;
    const f = @divExact(two_f, 2);
    var rows: i64 = 1;
    for (sh[0 .. sh.len - 1]) |d| rows *= d;
    if (rows <= 0 or rows * @divExact(f, 8) > std.math.maxInt(c_int)) return null;
    const m: c_int = @intCast(rows);

    if (kernel == null) {
        const in_names = [_][*:0]const u8{ "both", "silu" };
        const out_names = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_cuda_kernel_new("msv_swiglu_joined", in_vec, out_vec, SOURCE, "", true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        kernel = k;
    }

    var flat = mlx.mlx_array_new();
    defer free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, both, &[_]c_int{ m, two_f }, 2, s));

    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ m, f + pad }, 2, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, m * @divExact(f, 8), 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(config, "T", dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "F", f));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "PAD", pad));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "IL8", @backingInt(layout)));
    const ins = [_]mlx.mlx_array{ flat, try siluTable(s, dt) };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, kernel.?, in_vec, config, s));
    var y = mlx.mlx_array_new();
    defer free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    if (!logged) {
        logged = true;
        log.info("[embed] SwiGLU CUDA kernel engaged: rows={d} F={d} pad={d}\n", .{ m, f, pad });
    }

    var cols = mlx.mlx_array_new();
    defer free(cols);
    if (pad > 0) {
        const lo = [_]c_int{ 0, 0 };
        const hi = [_]c_int{ m, f };
        const st = [_]c_int{ 1, 1 };
        try mlx.check(mlx.mlx_slice(&cols, y, &lo, 2, &hi, 2, &st, 2, s));
    } else try mlx.check(mlx.mlx_array_set(&cols, y));

    var out_shape: [4]c_int = undefined;
    @memcpy(out_shape[0..sh.len], sh);
    out_shape[sh.len - 1] = f;
    var out = mlx.mlx_array_new();
    errdefer free(out);
    try mlx.check(mlx.mlx_reshape(&out, cols, &out_shape, sh.len, s));
    return out;
}

const testing = std.testing;

test "swiglu_cuda: every finite bf16 and f16 gate equals the MLX chain" {
    const ops = @import("../../../mlx/ops.zig");
    const act = @import("fused_activations.zig");
    const bf16BitEqual = @import("../../testing/parity.zig").bf16BitEqual;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!embed_device.measured(s)) return error.SkipZigTest;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        const patterns = try g.adopt(try act.all16BitPatterns(s, dt, testing.allocator));
        const inf: c_int = if (dt == .bfloat16) 0x7f80 else 0x7c00;
        const by_sign = try g.reshape(patterns, &.{ 2, 0x8000 });
        const gate = try g.sliceAxis(by_sign, 1, 0, inf);
        const up = try g.ones(ops.shape(gate), dt);
        const want = try g.mul(try g.mul(gate, try g.sigmoid(gate)), up);
        const both = try g.concat(&.{ gate, up }, 1);
        const got = try g.adopt((try joined(s, both, 0, .halves)) orelse return error.SwigluDeclined);
        try testing.expect(try bf16BitEqual(got, want, s));
    }
}

test "swiglu_cuda: joined rows equal MLX sigmoid and both multiplies in either layout, padded or tight" {
    const ops = @import("../../../mlx/ops.zig");
    const randn = @import("../dit/testkit.zig").randn;
    const bf16BitEqual = @import("../../testing/parity.zig").bf16BitEqual;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!embed_device.measured(s)) return error.SkipZigTest;
    for ([_]c_int{ 232, 1024, 3712 }) |rows| {
        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        const gate = try randn(&g, &.{ rows, 12288 }, 5, .bfloat16, 3);
        const up = try randn(&g, &.{ rows, 12288 }, 6, .bfloat16, 3);
        const want = try g.mul(try g.mul(gate, try g.sigmoid(gate)), up);
        const halves = try g.concat(&.{ gate, up }, 1);
        const shape = [_]c_int{ rows, 12288 / 8, 8 };
        const blocks = try g.concat(&.{ try g.reshape(gate, &shape), try g.reshape(up, &shape) }, 2);
        const interleaved = try g.reshape(blocks, ops.shape(halves));
        for ([_]c_int{ 0, 64 }) |pad| {
            for ([_]ops.Array{ halves, interleaved }, [_]Layout{ .halves, .interleave8 }) |both, layout| {
                const got = try g.adopt((try joined(s, both, pad, layout)) orelse return error.SwigluDeclined);
                try testing.expect(try bf16BitEqual(got, want, s));
            }
        }
    }
}

test "swiglu_cuda: an unaligned input gives the same bits as its aligned copy" {
    const hc = @import("../hc/hc_cuda.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!embed_device.measured(s)) return error.SkipZigTest;
    var b: hc.Bag = .{};
    defer b.free();
    var prng = std.Random.DefaultPrng.init(5);
    const n: c_int = 37 * 2 * 1024;
    const flat = b.keep(try hc.randArr(prng.random(), &.{n + 1}, 12.0, 0.0, .bfloat16, s));
    var tail = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&tail, flat, &[_]c_int{1}, 1, &[_]c_int{n + 1}, 1, &[_]c_int{1}, 1, s));
    var off = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&off, b.keep(tail), &[_]c_int{ 37, 2 * 1024 }, 2, s));
    _ = b.keep(off);
    // `x * 1` in bf16: the same values in a fresh (aligned) buffer.
    const one_f = b.keep(mlx.mlx_array_new_float(1.0));
    var one = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&one, one_f, .bfloat16, s));
    var aligned = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&aligned, off, b.keep(one), s));
    _ = b.keep(aligned);
    const from_off = b.keep((try joined(s, off, 0, .halves)) orelse return error.SwigluDeclined);
    const from_aligned = b.keep((try joined(s, aligned, 0, .halves)) orelse return error.SwigluDeclined);
    try testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, from_off, from_aligned));
}
