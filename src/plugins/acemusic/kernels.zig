//! ACE-Music's decoder kernels: the reference's tensor-matmul convolutions (`tensor_conv.py`: a wide one with the
//! decoder's epilogues, a narrow one for the output layer; M5 and later, FP16).

const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");
const device = @import("../../mlx/device.zig");

const S = mlx.mlx_stream;

pub const TENSOR_HEADER = kernelSource("plugins/acemusic/kernels/tensor_conv_header.metal");
pub const TENSOR_SOURCE = kernelSource("plugins/acemusic/kernels/tensor_conv.metal");
pub const NARROW_SOURCE = kernelSource("plugins/acemusic/kernels/narrow_conv.metal");

pub const TENSOR_INPUTS = [_][*:0]const u8{ "x", "w", "bias", "zeros", "shortcut", "alpha", "inverse_beta", "next_alpha", "next_inverse_beta" };
pub const NARROW_INPUTS = [_][*:0]const u8{ "x", "w", "bias", "zeros" };

var tensor_kernel: ?mlx.mlx_fast_metal_kernel = null;
/// Set once the wide kernel has dispatched (tests prove engagement with it).
pub var wide_engaged = false;
var narrow_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// Test seam: forces the tensor convolutions off (false) or on (true) whatever the hardware.
pub var tensor_override: ?bool = null;

/// The tensor convolutions run where MLX's own matmuls use the primitive: NAX, on a GPU stream.
pub fn tensorAvailable(s: S) bool {
    return mlx.streamIsGpu(s) and (tensor_override orelse device.naxAvailable());
}

fn make(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn powerOfTwo(v: c_int) bool {
    return v > 0 and (v & (v - 1)) == 0;
}

fn log2(v: c_int) c_int {
    return @intCast(std.math.log2_int(u32, @intCast(v)));
}

/// One wide convolution: `out` channels in `groups` (1 or 2) of `out / groups`, each with its own low width padding.
pub const Wide = struct {
    out: c_int,
    groups: c_int = 1,
    channels: c_int,
    kh: c_int,
    kw: c_int,
    low_h: c_int,
    low_w: [2]c_int,
};

/// What follows the convolution before the store (absent arrays are not read).
pub const Epilogue = struct {
    /// [b, h, w, shortcut_channels] at the input resolution, added to every phase.
    shortcut: ?mlx.mlx_array = null,
    /// This layer's Snake, per column: alpha and inverse_beta [w].
    snake: ?[2]mlx.mlx_array = null,
    /// The next block's Snake on the interleaved output (a second output z): [w * phases] each.
    snake_next: ?[2]mlx.mlx_array = null,
};

/// The geometry the wide kernel takes; null where it declines (a position is located with shifts and masks).
pub fn wideGeometry(c: Wide, b: c_int, h: c_int, w: c_int, e: Epilogue) ?[2][3]c_int {
    if (!powerOfTwo(h) or !powerOfTwo(w)) return null;
    const positions = b * h * w;
    if (@rem(positions, 64) != 0 or @rem(c.out, 32) != 0 or @rem(c.channels, 32) != 0 or @rem(c.out, c.groups) != 0) return null;
    if (e.shortcut) |sc| if (!powerOfTwo(mlx.getShape(sc)[3])) return null;
    const blocks_x = 2 * @divTrunc(c.out + 127, 128);
    const blocks_y = @divTrunc(@divTrunc(positions, 64) + 1, 2);
    return .{ .{ 256 * blocks_x, blocks_y, 1 }, .{ 256, 1, 1 } };
}

pub const WideOut = struct { y: mlx.mlx_array, z: ?mlx.mlx_array };

/// x [b, h, w, channels] f16 -> y [b, h, w, out] (and z with `snake_next`); `w` [taps * channels, out], `bias`
/// [out], `zeros` [channels + 32], all f16. Null where the geometry is outside the kernel.
pub fn wide(x: mlx.mlx_array, weight: mlx.mlx_array, bias: mlx.mlx_array, zeros: mlx.mlx_array, c: Wide, e: Epilogue, s: S) !?WideOut {
    const sh = mlx.getShape(x);
    if (sh.len != 4 or sh[3] != c.channels) return null;
    const geo = wideGeometry(c, sh[0], sh[1], sh[2], e) orelse return null;
    if (tensor_kernel == null) tensor_kernel = try make("msv_acemusic_tensor_conv", &TENSOR_INPUTS, &.{ "y", "z" }, TENSOR_SOURCE, TENSOR_HEADER);
    const sc_channels: c_int = if (e.shortcut) |sc| mlx.getShape(sc)[3] else c.out;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const y_shape = [_]c_int{ sh[0], sh[1], sh[2], c.out };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &y_shape, 4, .float16));
    const one = [_]c_int{1};
    if (e.snake_next != null) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &y_shape, 4, .float16)) else try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &one, 1, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, geo[0][0], geo[0][1], geo[0][2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, geo[1][0], geo[1][1], geo[1][2]));
    inline for (.{
        .{ "POSITIONS", sh[0] * sh[1] * sh[2] },             .{ "OUT", c.out },                 .{ "GROUP_OUT", @divExact(c.out, c.groups) },
        .{ "CHANNELS", c.channels },                         .{ "KERNEL_HEIGHT", c.kh },        .{ "KERNEL_WIDTH", c.kw },
        .{ "LOW_HEIGHT", c.low_h },                          .{ "LOW_WIDTH_0", c.low_w[0] },    .{ "LOW_WIDTH_1", c.low_w[1] },
        .{ "WIDTH", sh[2] },                                 .{ "LOG_WIDTH", log2(sh[2]) },     .{ "HEIGHT", sh[1] },
        .{ "SHORTCUT_CHANNELS", sc_channels },               .{ "PHASES", @divExact(c.out, sc_channels) },
    }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "SHORTCUT", e.shortcut != null));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "SNAKE", e.snake != null));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "SNAKE_NEXT", e.snake_next != null));
    // An input an epilogue does not read is bound to `zeros`.
    const sn = e.snake orelse [2]mlx.mlx_array{ zeros, zeros };
    const nx = e.snake_next orelse [2]mlx.mlx_array{ zeros, zeros };
    const ins = [_]mlx.mlx_array{ x, weight, bias, zeros, e.shortcut orelse zeros, sn[0], sn[1], nx[0], nx[1] };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, tensor_kernel.?, in_vec, cfg, s));
    wide_engaged = true;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    var z = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&z, outs, 1));
    if (e.snake_next == null) {
        _ = mlx.mlx_array_free(z);
        return .{ .y = y, .z = null };
    }
    return .{ .y = y, .z = z };
}

/// The geometry the narrow kernel takes; null where it declines.
pub fn narrowGeometry(out: c_int, channels: c_int, b: c_int, h: c_int, w: c_int) ?[2][3]c_int {
    if (out < 1 or out > 16 or @rem(channels, 16) != 0 or !powerOfTwo(h) or !powerOfTwo(w) or @rem(w, 32) != 0) return null;
    const positions = b * h * w;
    return .{ .{ 256 * @divTrunc(positions + 255, 256), 1, 1 }, .{ 256, 1, 1 } };
}

/// x [b, h, w, channels] f16 -> [b, h, w, out] with `weight` [out, kh, kw, channels], `bias` [out], `zeros`
/// [channels + 16]; `low` the low padding (the high padding is the kernel's rest). Null outside the kernel.
pub fn narrow(x: mlx.mlx_array, weight: mlx.mlx_array, bias: mlx.mlx_array, zeros: mlx.mlx_array, low: [2]c_int, s: S) !?mlx.mlx_array {
    const sh = mlx.getShape(x);
    const ws = mlx.getShape(weight);
    if (sh.len != 4 or ws.len != 4 or ws[3] != sh[3]) return null;
    const geo = narrowGeometry(ws[0], sh[3], sh[0], sh[1], sh[2]) orelse return null;
    if (narrow_kernel == null) narrow_kernel = try make("msv_acemusic_narrow_conv", &NARROW_INPUTS, &.{"y"}, NARROW_SOURCE, TENSOR_HEADER);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sh[0], sh[1], sh[2], ws[0] }, 4, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, geo[0][0], geo[0][1], geo[0][2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, geo[1][0], geo[1][1], geo[1][2]));
    inline for (.{
        .{ "POSITIONS", sh[0] * sh[1] * sh[2] }, .{ "OUT", ws[0] },        .{ "CHANNELS", sh[3] },  .{ "TAPS", ws[1] * ws[2] },
        .{ "KERNEL_HEIGHT", ws[1] },             .{ "KERNEL_WIDTH", ws[2] }, .{ "LOW_HEIGHT", low[0] }, .{ "LOW_WIDTH", low[1] },
        .{ "WIDTH", sh[2] },                     .{ "LOG_WIDTH", log2(sh[2]) }, .{ "HEIGHT", sh[1] },
    }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    const ins = [_]mlx.mlx_array{ x, weight, bias, zeros };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, narrow_kernel.?, in_vec, cfg, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}
