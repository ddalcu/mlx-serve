//! Lossless 2-mode (direct-4 / raw) packing for MXFP4 E8M0 expert scale banks (`uint8 [E, rows, groups]`).
//! Experts whose scales lie in at most four consecutive normal exponents (`1 <= min_e`, `max_e <= 240`,
//! `max_e - min_e <= 3`) pack to 2 bits/scale in `codes` on GPU; remaining experts stay uncompressed in `raw`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;

const A = mlx.mlx_array;

pub const UNPACK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/e8m0_unpack.metal");
pub const UNPACK_INS = [_][*:0]const u8{ "codes", "raw", "meta" };

/// Per-expert `meta[e]` `u32` word layout (mirrored in `dec_moe_fp4_header.metal` & `e8m0_unpack.metal`):
///   bit  31 == 0 (direct-4): `bits 30..8` = `direct_idx` into `codes`, `bits 7..0` = `min_e`
///     with `1 <= min_e`, `max_e <= direct_max_exp`, `max_e - min_e <= 3`, so `exp = min_e + code`
///     and `(min_e + 14 + code) << 23` matches `dec_fp4_scale` bit for bit.
///   bit  31 == 1 (`meta_flag_raw`): `bits 30..0` = `raw_idx` into `raw` (`uint8` uncompressed bytes).
pub const meta_flag_raw: u32 = 0x8000_0000;
/// Upper bound on exponents eligible for direct-4 (`e + 14 <= 254` stays a normal finite float32).
pub const direct_max_exp: u8 = 240;
/// Max experts whose `direct_idx` fits in `meta[e]` bits 30..8 (23 bits).
pub const max_experts: u32 = 1 << 23;

/// Build the Metal kernel that materializes packed E8M0 scales back to `uint8 [E, rows, groups]`.
pub fn buildUnpack() !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(&UNPACK_INS, UNPACK_INS.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const outs = [_][*:0]const u8{"out"};
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new("dsv41_e8m0_unpack", iv, ov, UNPACK_SOURCE, "", true, false);
    if (kern.ctx == null) return error.MetalKernelFailed;
    return kern;
}

/// Materialize `ps` to a fresh `uint8 [E, rows, groups]` MLX array on stream `s`. Caller owns the returned array.
pub fn unpackToArray(kern: mlx.mlx_fast_metal_kernel, ps: PackedScales, s: mlx.mlx_stream) !A {
    if (ps.expert_scales > std.math.maxInt(c_int)) return error.InvalidScaleShape;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ @intCast(ps.n_experts), @intCast(ps.rows), @intCast(ps.groups) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, shape.len, .uint8));
    const units: usize = if ((ps.expert_scales & 15) == 0) ps.expert_code_bytes >> 2 else ps.expert_code_bytes;
    const grid_x: usize = (units + 255) / 256 * 256;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(grid_x), @intCast(ps.n_experts), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", @intCast(ps.n_experts)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXPERT_SCALES", @intCast(ps.expert_scales)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXPERT_CODE_BYTES", @intCast(ps.expert_code_bytes)));
    const ins = [_]A{ ps.codes, ps.raw, ps.meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&out, ov, 0)) catch |err| {
        _ = mlx.mlx_array_free(out);
        return err;
    };
    return out;
}

/// Resident MLX arrays holding a packed `[E, rows, groups]` E8M0 scale bank.
pub const PackedScales = struct {
    codes: A, // uint8 [max(1, n_direct * expert_code_bytes)]
    raw: A, // uint8 [max(1, n_raw * expert_scales)]
    meta: A, // uint32 [E]
    n_experts: u32,
    rows: u32,
    groups: u32,
    expert_scales: u32,
    expert_code_bytes: u32,
    n_direct: u32,
    n_raw: u32,

    pub fn free(self: PackedScales) void {
        inline for (.{ self.codes, self.raw, self.meta }) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x);
        }
    }

    pub fn packedBytes(self: PackedScales) u64 {
        const c_bytes = @max(@as(u64, 1), @as(u64, self.n_direct) * self.expert_code_bytes);
        const r_bytes = @max(@as(u64, 1), @as(u64, self.n_raw) * self.expert_scales);
        return c_bytes + r_bytes + @as(u64, self.n_experts) * @sizeOf(u32);
    }

    /// One-expert view for Metal decode bindings so MLX bills a small array per dispatch while the
    /// underlying buffer pointer still addresses all experts.
    pub fn oneExpertView(self: PackedScales, s: mlx.mlx_stream) !PackedScales {
        if (self.expert_scales > std.math.maxInt(c_int)) return error.InvalidScaleShape;
        var out = self;
        const c_len: c_int = @intCast(@min(@max(@as(u64, 1), @as(u64, self.n_direct) * self.expert_code_bytes), self.expert_code_bytes));
        const r_len: c_int = @intCast(@min(@max(@as(u64, 1), @as(u64, self.n_raw) * self.expert_scales), self.expert_scales));
        var cv = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cv);
        try mlx.check(mlx.mlx_slice(&cv, self.codes, &[_]c_int{0}, 1, &[_]c_int{c_len}, 1, &[_]c_int{1}, 1, s));
        var rv = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(rv);
        try mlx.check(mlx.mlx_slice(&rv, self.raw, &[_]c_int{0}, 1, &[_]c_int{r_len}, 1, &[_]c_int{1}, 1, s));
        var mv = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(mv);
        try mlx.check(mlx.mlx_slice(&mv, self.meta, &[_]c_int{0}, 1, &[_]c_int{1}, 1, &[_]c_int{1}, 1, s));
        out.codes = cv;
        out.raw = rv;
        out.meta = mv;
        return out;
    }
};

/// Pack a `[E, rows, groups]` `uint8` MLX scale bank on GPU into resident `PackedScales` arrays.
/// Only the E-element per-expert min/max vectors are read back to host to build `meta`.
/// Returns `null` when `require_savings` is true and packing would not reduce resident bytes.
pub fn packArray(a: std.mem.Allocator, scales: A, s: mlx.mlx_stream, require_savings: bool) !?PackedScales {
    if (scales.ctx == null or mlx.mlx_array_dtype(scales) != .uint8) return error.InvalidScaleShape;
    const sh = mlx.getShape(scales);
    if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[2] <= 0) return error.InvalidScaleShape;
    const n_experts: u32 = @intCast(sh[0]);
    const rows: u32 = @intCast(sh[1]);
    const groups: u32 = @intCast(sh[2]);
    if (n_experts > max_experts) return error.TooManyExperts;
    const es_u64 = @as(u64, rows) * @as(u64, groups);
    if (es_u64 > std.math.maxInt(c_int)) return error.InvalidScaleShape;
    const expert_scales: u32 = @intCast(es_u64);
    const expert_code_bytes: u32 = @intCast((es_u64 + 3) / 4);
    const total = std.math.mul(u64, n_experts, es_u64) catch return error.InvalidScaleShape;

    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, scales, &[_]c_int{ @intCast(n_experts), @intCast(expert_scales) }, 2, s));

    var mn_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mn_raw);
    try mlx.check(mlx.mlx_min_axis(&mn_raw, flat, 1, false, s));
    var mx_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mx_raw);
    try mlx.check(mlx.mlx_max_axis(&mx_raw, flat, 1, false, s));
    var mn_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mn_arr);
    try mlx.check(mlx.mlx_contiguous(&mn_arr, mn_raw, false, s));
    var mx_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mx_arr);
    try mlx.check(mlx.mlx_contiguous(&mx_arr, mx_raw, false, s));
    {
        const mm = [_]A{ mn_arr, mx_arr };
        const v = mlx.mlx_vector_array_new_data(&mm, mm.len);
        defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_eval(v));
    }
    const mn_ptr = mlx.mlx_array_data_uint8(mn_arr) orelse return error.InvalidScaleShape;
    const mx_ptr = mlx.mlx_array_data_uint8(mx_arr) orelse return error.InvalidScaleShape;

    const meta = try a.alloc(u32, n_experts);
    defer a.free(meta);
    const direct_ids = try a.alloc(u32, n_experts);
    defer a.free(direct_ids);
    const direct_bases = try a.alloc(u8, n_experts);
    defer a.free(direct_bases);
    const raw_ids = try a.alloc(u32, n_experts);
    defer a.free(raw_ids);

    var n_direct: u32 = 0;
    var n_raw: u32 = 0;
    for (0..n_experts) |e| {
        const mn = mn_ptr[e];
        const mx = mx_ptr[e];
        if (mn >= 1 and mx <= direct_max_exp and mx - mn <= 3) {
            meta[e] = (n_direct << 8) | mn;
            direct_ids[n_direct] = @intCast(e);
            direct_bases[n_direct] = mn;
            n_direct += 1;
        } else {
            meta[e] = meta_flag_raw | n_raw;
            raw_ids[n_raw] = @intCast(e);
            n_raw += 1;
        }
    }

    const c_bytes_u64 = @as(u64, n_direct) * expert_code_bytes;
    const r_bytes_u64 = @as(u64, n_raw) * expert_scales;
    const packed_total = @max(@as(u64, 1), c_bytes_u64) + @max(@as(u64, 1), r_bytes_u64) + @as(u64, n_experts) * @sizeOf(u32);
    if (require_savings and packed_total >= total) return null;
    if (c_bytes_u64 > std.math.maxInt(c_int) or r_bytes_u64 > std.math.maxInt(c_int)) return error.InvalidScaleShape;

    const dummy_u8 = [_]u8{0};
    var codes_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(codes_arr);
    if (n_direct == 0) {
        _ = mlx.mlx_array_free(codes_arr);
        codes_arr = mlx.mlx_array_new_data(&dummy_u8, &[_]c_int{1}, 1, .uint8);
        if (codes_arr.ctx == null) return error.OutOfMemory;
    } else {
        const d_ids = mlx.mlx_array_new_data(direct_ids.ptr, &[_]c_int{@intCast(n_direct)}, 1, .uint32);
        if (d_ids.ctx == null) return error.OutOfMemory;
        defer _ = mlx.mlx_array_free(d_ids);
        const d_bases = mlx.mlx_array_new_data(direct_bases.ptr, &[_]c_int{ @intCast(n_direct), 1 }, 2, .uint8);
        if (d_bases.ctx == null) return error.OutOfMemory;
        defer _ = mlx.mlx_array_free(d_bases);
        var taken = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(taken);
        try mlx.check(mlx.mlx_take_axis(&taken, flat, d_ids, 0, s));
        var delta = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(delta);
        try mlx.check(mlx.mlx_subtract(&delta, taken, d_bases, s));

        const pad: c_int = @intCast((4 - (expert_scales % 4)) % 4);
        var padded = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(padded);
        const src_for_q = if (pad == 0) delta else blk: {
            const zero = mlx.mlx_array_new_data(&dummy_u8, &[_]c_int{}, 0, .uint8);
            if (zero.ctx == null) return error.OutOfMemory;
            defer _ = mlx.mlx_array_free(zero);
            try mlx.check(mlx.mlx_pad(&padded, delta, &[_]c_int{1}, 1, &[_]c_int{0}, 1, &[_]c_int{pad}, 1, zero, "constant", s));
            break :blk padded;
        };
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        try mlx.check(mlx.mlx_reshape(&q, src_for_q, &[_]c_int{ @intCast(n_direct), @intCast(expert_code_bytes), 4 }, 3, s));
        const shift_vals = [_]u8{ 0, 2, 4, 6 };
        const shifts = mlx.mlx_array_new_data(&shift_vals, &[_]c_int{ 1, 1, 4 }, 3, .uint8);
        if (shifts.ctx == null) return error.OutOfMemory;
        defer _ = mlx.mlx_array_free(shifts);
        var shifted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(shifted);
        try mlx.check(mlx.mlx_left_shift(&shifted, q, shifts, s));
        var summed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(summed);
        try mlx.check(mlx.mlx_sum_axis(&summed, shifted, 2, false, s));
        var u8_codes = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u8_codes);
        try mlx.check(mlx.mlx_astype(&u8_codes, summed, .uint8, s));
        try mlx.check(mlx.mlx_reshape(&codes_arr, u8_codes, &[_]c_int{@intCast(c_bytes_u64)}, 1, s));
    }

    var raw_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(raw_arr);
    if (n_raw == 0) {
        _ = mlx.mlx_array_free(raw_arr);
        raw_arr = mlx.mlx_array_new_data(&dummy_u8, &[_]c_int{1}, 1, .uint8);
        if (raw_arr.ctx == null) return error.OutOfMemory;
    } else {
        const r_ids = mlx.mlx_array_new_data(raw_ids.ptr, &[_]c_int{@intCast(n_raw)}, 1, .uint32);
        if (r_ids.ctx == null) return error.OutOfMemory;
        defer _ = mlx.mlx_array_free(r_ids);
        var taken = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(taken);
        try mlx.check(mlx.mlx_take_axis(&taken, flat, r_ids, 0, s));
        try mlx.check(mlx.mlx_reshape(&raw_arr, taken, &[_]c_int{@intCast(r_bytes_u64)}, 1, s));
    }

    const meta_arr = mlx.mlx_array_new_data(meta.ptr, &[_]c_int{@intCast(n_experts)}, 1, .uint32);
    if (meta_arr.ctx == null) return error.OutOfMemory;
    errdefer _ = mlx.mlx_array_free(meta_arr);

    const out: PackedScales = .{
        .codes = codes_arr,
        .raw = raw_arr,
        .meta = meta_arr,
        .n_experts = n_experts,
        .rows = rows,
        .groups = groups,
        .expert_scales = expert_scales,
        .expert_code_bytes = expert_code_bytes,
        .n_direct = n_direct,
        .n_raw = n_raw,
    };
    const arrs = [_]A{ out.codes, out.raw, out.meta };
    const v = mlx.mlx_vector_array_new_data(&arrs, arrs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
    return out;
}

const testing = std.testing;

test "e8m0_pack: GPU packArray and Metal unpackToArray round-trip bit-exact across direct-4, raw, vec4 and odd shapes" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const kern = try buildUnpack();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);

    // Bar: covers both 16-aligned vec4 unpack (rows=32, groups=8) and non-multiple-of-4 scalar unpack (rows=17, groups=9).
    for ([_][2]u32{ .{ 17, 9 }, .{ 32, 8 } }) |rg| {
        const E: u32 = 8;
        const rows = rg[0];
        const groups = rg[1];
        const es: usize = rows * groups;
        const raw = try a.alloc(u8, E * es);
        defer a.free(raw);
        for (0..E) |e| {
            const dst = raw[e * es ..][0..es];
            for (dst, 0..) |*b, i| b.* = switch (e) {
                0 => @intCast(1 + (i % 4)), // min=1, max=4 -> direct-4
                1 => @intCast(237 + (i % 4)), // min=237, max=240 -> direct-4
                2 => @intCast(119 + (i % 4)), // typical DeepSeek bank -> direct-4
                3 => if (i == 0) 0 else 1, // min=0 -> raw
                4 => if (i == 0) 241 else 238, // max=241 -> raw
                5 => @intCast(119 + (i % 5)), // span=4 -> raw
                6 => @intCast(i & 0xFF), // full byte range -> raw
                else => 121, // constant -> direct-4
            };
        }
        const in_arr = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ @intCast(E), @intCast(rows), @intCast(groups) }, 3, .uint8);
        defer _ = mlx.mlx_array_free(in_arr);

        const ps = (try packArray(a, in_arr, s, false)).?;
        defer ps.free();
        try testing.expectEqual(@as(u32, 4), ps.n_direct);
        try testing.expectEqual(@as(u32, 4), ps.n_raw);

        const out_arr = try unpackToArray(kern, ps, s);
        defer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_array_eval(out_arr));
        const got = mlx.mlx_array_data_uint8(out_arr) orelse return error.TestUnexpectedResult;
        try testing.expectEqualSlices(u8, raw, got[0..raw.len]);

        const view = try ps.oneExpertView(s);
        defer view.free();
        try testing.expectEqual(@as(c_int, @intCast(ps.expert_code_bytes)), mlx.getShape(view.codes)[0]);
        try testing.expectEqual(@as(c_int, @intCast(ps.expert_scales)), mlx.getShape(view.raw)[0]);
        try testing.expectEqual(@as(c_int, 1), mlx.getShape(view.meta)[0]);
    }

    // Bar: all-raw bank returns null under require_savings=true and round-trips when forced (n_direct == 0).
    {
        const E: u32 = 4;
        const rows: u32 = 16;
        const groups: u32 = 8;
        const raw = try a.alloc(u8, E * rows * groups);
        defer a.free(raw);
        for (raw, 0..) |*b, i| b.* = @intCast(110 + (i % 10));
        const in_arr = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ E, rows, groups }, 3, .uint8);
        defer _ = mlx.mlx_array_free(in_arr);
        try testing.expectEqual(@as(?PackedScales, null), try packArray(a, in_arr, s, true));
        const ps = (try packArray(a, in_arr, s, false)).?;
        defer ps.free();
        try testing.expectEqual(@as(u32, 0), ps.n_direct);
        try testing.expectEqual(@as(u32, E), ps.n_raw);
        const out_arr = try unpackToArray(kern, ps, s);
        defer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_array_eval(out_arr));
        const got = mlx.mlx_array_data_uint8(out_arr) orelse return error.TestUnexpectedResult;
        try testing.expectEqualSlices(u8, raw, got[0..raw.len]);
    }
}
