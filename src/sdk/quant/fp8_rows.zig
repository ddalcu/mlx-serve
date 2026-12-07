//! e4m3 weights at 128-wide blocks: row-scaled linears (`.weight` u8 codes beside f32 `.scales`, `Layout.fp8_rows`)
//! and 128x128-tile slabs (ModelOpt's FP8_PB_WO).
const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../util/log.zig");

pub const FP8_BLOCK = 128;

/// e4m3 codes `[tp * per, K]` with their 128x128 f32 tile scales, as bf16 `[tp, per, K]`.
pub fn dequantSlabs(codes: mlx.mlx_array, scales: mlx.mlx_array, tp: u32, per: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(codes);
    const k: c_int = sh[1];
    const kb = @divExact(k, FP8_BLOCK);
    const nb: c_int = @intCast((per + FP8_BLOCK - 1) / FP8_BLOCK);
    const pad: c_int = nb * FP8_BLOCK - @as(c_int, @intCast(per));
    const t: c_int = @intCast(tp);
    const sc_sh = mlx.getShape(scales);
    // A plain linear may carry spare scale rows past its last tile.
    if (sh.len != 2 or sc_sh.len != 2 or sc_sh[1] != kb or (if (tp == 1) sc_sh[0] < nb else sc_sh[0] != t * nb)) return error.InvalidFp8Scales;

    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_from_fp8(&f, codes, .float32, s));
    var slabs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slabs);
    try mlx.check(mlx.mlx_reshape(&slabs, f, &[_]c_int{ t, @intCast(per), k }, 3, s));
    const zero = mlx.mlx_array_new_float(0);
    defer _ = mlx.mlx_array_free(zero);
    var padded = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(padded);
    try mlx.check(mlx.mlx_pad(&padded, slabs, &[_]c_int{1}, 1, &[_]c_int{0}, 1, &[_]c_int{pad}, 1, zero, "constant", s));
    var tiles = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tiles);
    try mlx.check(mlx.mlx_reshape(&tiles, padded, &[_]c_int{ t, nb, FP8_BLOCK, kb, FP8_BLOCK }, 5, s));
    var used = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(used);
    try mlx.check(mlx.mlx_slice(&used, scales, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ t * nb, kb }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var grid = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(grid);
    try mlx.check(mlx.mlx_reshape(&grid, used, &[_]c_int{ t, nb, 1, kb, 1 }, 5, s));
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, tiles, grid, s));
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_reshape(&rows, scaled, &[_]c_int{ t, nb * FP8_BLOCK, k }, 3, s));
    var kept = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kept);
    try mlx.check(mlx.mlx_slice(&kept, rows, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ t, @intCast(per), k }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, kept, .bfloat16, s));
    return out;
}

/// Row-scaled e4m3 (`.weight` u8 codes `[R, K]`, `.scales` f32 `[R, K / 128]`): neither affine's
/// bf16 scales nor MX's u8 ones. A new format that stores this pair must get its own test here,
/// or `qmatmul` routes it through `fp8Linear`.
pub fn isRowScaledFp8(w: mlx.mlx_array, sc: mlx.mlx_array) bool {
    if (w.ctx == null or sc.ctx == null) return false;
    return mlx.mlx_array_dtype(w) == .uint8 and mlx.mlx_array_dtype(sc) == .float32;
}

/// A row-scaled e4m3 weight decoded to bf16 `[R, K]`.
fn dequantRows(w: mlx.mlx_array, sc: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(w);
    const ssh = mlx.getShape(sc);
    if (sh.len != 2 or ssh.len != 2 or ssh[0] != sh[0] or ssh[1] * FP8_BLOCK != sh[1]) return error.InvalidFp8Scales;
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_from_fp8(&f, w, .bfloat16, s));
    var tiles = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tiles);
    try mlx.check(mlx.mlx_reshape(&tiles, f, &[_]c_int{ sh[0], ssh[1], FP8_BLOCK }, 3, s));
    var sb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sb);
    try mlx.check(mlx.mlx_astype(&sb, sc, .bfloat16, s));
    var grid = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(grid);
    try mlx.check(mlx.mlx_reshape(&grid, sb, &[_]c_int{ sh[0], ssh[1], 1 }, 3, s));
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, tiles, grid, s));
    var dense = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dense);
    try mlx.check(mlx.mlx_reshape(&dense, scaled, &[_]c_int{ sh[0], sh[1] }, 2, s));
    return dense;
}

/// `x @ W^T` for a row-scaled e4m3 weight. Decode and verify widths read the stored codes in
/// place (`gemv`); wider inputs decode to bf16 one projection at a time, so the resident bytes
/// stay the stored ones either way.
pub fn fp8Linear(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    if (try gemv(x, w, sc, s)) |y| return y;
    const dense = try dequantRows(w, sc, s);
    defer _ = mlx.mlx_array_free(dense);
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, dense, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, x, wt, s));
    return out;
}

// e4m3 GEMV ported from sushi's fp8_block.zig (beamivalice/sushi, MIT): each simdgroup owns NR
// weight rows for all M input rows, lanes stride a row in 16-byte chunks, products sum in f32.
// The e4m3 decode is MLX's (fp4.zig's SCALE_HEADER): S.1111.111 reads as NaN.
pub const GEMV_HEADER = @import("fp4.zig").SCALE_HEADER ++ kernelSource("kernels/quant/fp8_rows_gemv_header.metal");
pub const GEMV_SOURCE = kernelSource("kernels/quant/fp8_rows_gemv.metal");
const GEMV_MAX_ROWS = 8;
const GemvKey = struct { m: c_int, n: c_int, k: c_int, dt: mlx.mlx_dtype };
var gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemv_keys: [64]GemvKey = undefined;
var gemv_cfgs: [64]?mlx.mlx_fast_metal_kernel_config = @splat(null);
var gemv_next: usize = 0;

fn gemvConfig(key: GemvKey) !mlx.mlx_fast_metal_kernel_config {
    for (gemv_cfgs, 0..) |c, i| if (c != null and std.meta.eql(gemv_keys[i], key)) return c.?;
    // Past four rows two weight rows per simdgroup share each x read.
    const nr: c_int = if (key.m <= 4) 1 else 2;
    const sgs: c_int = if (key.m <= 4) 2 else 8;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ key.m, key.n }, 2, key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * sgs * @divTrunc(key.n + nr * sgs - 1, nr * sgs), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * sgs, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dt));
    inline for (.{ .{ "M", key.m }, .{ "N", key.n }, .{ "K", key.k }, .{ "NR", nr }, .{ "SGS", sgs } }) |t|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t[0], t[1]));
    const slot = gemv_next % gemv_cfgs.len;
    if (gemv_cfgs[slot]) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
    gemv_keys[slot] = key;
    gemv_cfgs[slot] = c;
    gemv_next += 1;
    return c;
}

/// `x @ W^T` over the stored codes for up to `GEMV_MAX_ROWS` input rows on the GPU; null otherwise.
fn gemv(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, s: mlx.mlx_stream) !?mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const wsh = mlx.getShape(w);
    const dt = mlx.mlx_array_dtype(x);
    if (!mlx.streamIsGpu(s) or xsh.len == 0 or wsh.len != 2 or xsh[xsh.len - 1] != wsh[1] or @rem(wsh[1], FP8_BLOCK) != 0) return null;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;
    var m: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |d| m *= d;
    if (m < 1 or m > GEMV_MAX_ROWS) return null;
    if (gemv_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "w", "scales" };
        const outs = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_metal_kernel_new("msv_fp8_gemv", in_vec, out_vec, GEMV_SOURCE, GEMV_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        gemv_kernel = k;
        log.info("[fp8] e4m3 GEMV engaged (up to {d} rows)\n", .{GEMV_MAX_ROWS});
    }
    const cfg = try gemvConfig(.{ .m = m, .n = wsh[0], .k = wsh[1], .dt = dt });
    const in_vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ x, w, sc }, 3);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, gemv_kernel.?, in_vec, cfg, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_vector_array_get(&flat, out_vec, 0));
    var lead: [8]c_int = undefined;
    if (xsh.len > lead.len) return null;
    @memcpy(lead[0..xsh.len], xsh);
    lead[xsh.len - 1] = wsh[0];
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, flat, &lead, xsh.len, s));
    return out;
}

const testing = std.testing;

fn cpuStream() mlx.mlx_stream {
    return mlx.mlx_default_cpu_stream_new();
}

fn e4m3(code: u8) f32 {
    const sign: f32 = if (code & 0x80 != 0) -1 else 1;
    const e: i32 = (code >> 3) & 0xF;
    const m: f32 = @floatFromInt(code & 7);
    if (e == 0) return sign * m / 8 * std.math.pow(f32, 2, -6);
    return sign * (1 + m / 8) * std.math.pow(f32, 2, @floatFromInt(e - 7));
}

test "fp8 rows: block-FP8 slabs dequantize with their own partial last tile" {
    const s = cpuStream();
    defer _ = mlx.mlx_stream_free(s);
    // 2 slabs of 130 rows (a full tile and a 2-row tile each), K = 256 (two column tiles).
    const tp = 2;
    const per = 130;
    const k = 256;
    var codes: [tp * per * k]u8 = undefined;
    for (&codes, 0..) |*c, i| c.* = @intCast((i * 37 + 11) % 0x78); // positive finite e4m3
    var scales: [tp * 2 * 2]f32 = undefined;
    for (&scales, 0..) |*sc, i| sc.* = 0.25 + @as(f32, @floatFromInt(i)) * 0.125;
    const c_arr = mlx.mlx_array_new_data(&codes, &[_]c_int{ tp * per, k }, 2, .uint8);
    defer _ = mlx.mlx_array_free(c_arr);
    const s_arr = mlx.mlx_array_new_data(&scales, &[_]c_int{ tp * 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(s_arr);
    const out = try dequantSlabs(c_arr, s_arr, tp, per, s);
    defer _ = mlx.mlx_array_free(out);
    try testing.expectEqualSlices(c_int, &.{ tp, per, k }, mlx.getShape(out));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, out, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const got = mlx.mlx_array_data_float32(f).?;
    for ([_][3]usize{ .{ 0, 0, 0 }, .{ 0, 127, 255 }, .{ 0, 128, 3 }, .{ 0, 129, 200 }, .{ 1, 5, 130 }, .{ 1, 129, 255 } }) |at| {
        const r = at[0] * per + at[1];
        const tile_row = at[0] * 2 + at[1] / 128;
        const want = e4m3(codes[r * k + at[2]]) * scales[tile_row * 2 + at[2] / 128];
        try testing.expectApproxEqRel(want, got[(at[0] * per + at[1]) * k + at[2]], 1e-2);
    }
}
