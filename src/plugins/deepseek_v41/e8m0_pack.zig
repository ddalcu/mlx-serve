//! Lossless 2-mode (direct-4 / raw) packing for MXFP4 E8M0 expert scale banks (`uint8 [E, rows, groups]`).
//! Experts whose scales lie in at most four consecutive normal exponents (`1 <= min_e`, `max_e <= 240`,
//! `max_e - min_e <= 3`) pack to 2 bits/scale in `codes`; remaining experts stay uncompressed in `raw`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };

pub const UNPACK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/e8m0_unpack.metal");
pub const UNPACK_INS = [_][*:0]const u8{ "codes", "raw", "meta" };

/// Per-expert `meta[e]` `u32` word layout (mirrored in `dec_moe_fp4_packed_header.metal` & `e8m0_unpack.metal`):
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

/// Materialize `ps` to a fresh `uint8 [E, rows, groups]` MLX array on stream `s`.
/// Caller owns the returned array.
pub fn unpackToArray(kern: mlx.mlx_fast_metal_kernel, ps: PackedScales, s: mlx.mlx_stream) !A {
    if (ps.expert_scales > std.math.maxInt(c_int)) return error.InvalidScaleShape;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ @intCast(ps.n_experts), @intCast(ps.rows), @intCast(ps.groups) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, shape.len, .uint8));
    const grid_x: usize = (@as(usize, ps.expert_code_bytes) + 255) / 256 * 256;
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

/// Host-side encoded buffers for a `[n_experts, rows, groups]` E8M0 scale bank.
pub const Encoded = struct {
    codes: []u8,
    raw: []u8,
    meta: []u32,
    n_experts: u32,
    rows: u32,
    groups: u32,
    expert_scales: u32,
    expert_code_bytes: u32,
    n_direct: u32,
    n_raw: u32,

    pub fn deinit(self: *Encoded, a: std.mem.Allocator) void {
        a.free(self.codes);
        a.free(self.raw);
        a.free(self.meta);
        self.* = undefined;
    }

    /// Total payload bytes across `codes`, `raw`, and per-expert `meta` (matching device allocation).
    pub fn totalBytes(self: *const Encoded) usize {
        return @max(1, self.codes.len) + @max(1, self.raw.len) + self.meta.len * @sizeOf(u32);
    }
};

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
        const m_bytes = @as(u64, self.n_experts) * @sizeOf(u32);
        return c_bytes + r_bytes + m_bytes;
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

/// Returns `min_e` (`1..=direct_max_exp`) if `src` fits direct-4, or `0` for raw fallback.
fn classifyExpert(src: []const u8) u8 {
    var mn: u8 = 255;
    var mx: u8 = 0;
    const Vec = @Vector(16, u8);
    var i: usize = 0;
    if (src.len >= 16) {
        var vmn: Vec = @splat(255);
        var vmx: Vec = @splat(0);
        while (src.len - i >= 16) : (i += 16) {
            const v: Vec = src[i..][0..16].*;
            vmn = @min(vmn, v);
            vmx = @max(vmx, v);
        }
        mn = @reduce(.Min, vmn);
        mx = @reduce(.Max, vmx);
    }
    while (i < src.len) : (i += 1) {
        const b = src[i];
        if (b < mn) mn = b;
        if (b > mx) mx = b;
    }
    if (mn >= 1 and mx <= direct_max_exp and mx - mn <= 3) return mn;
    return 0;
}

fn classifyRange(src_all: []const u8, expert_scales: u32, bases: []u8, e_lo: usize, e_hi: usize) void {
    const es: usize = expert_scales;
    for (e_lo..e_hi) |e| bases[e] = classifyExpert(src_all[e * es ..][0..es]);
}

fn packRange(
    src_all: []const u8,
    meta: []const u32,
    codes: []u8,
    raw: []u8,
    expert_scales: u32,
    expert_code_bytes: u32,
    e_lo: usize,
    e_hi: usize,
) void {
    const es: usize = expert_scales;
    const ecb: usize = expert_code_bytes;
    for (e_lo..e_hi) |e| {
        const src = src_all[e * es ..][0..es];
        const mv = meta[e];
        if ((mv & meta_flag_raw) != 0) {
            const raw_idx: usize = mv & 0x7FFF_FFFF;
            @memcpy(raw[raw_idx * es ..][0..es], src);
        } else {
            const base: u8 = @intCast(mv & 0xFF);
            const direct_idx: usize = mv >> 8;
            const dst = codes[direct_idx * ecb ..][0..ecb];
            var i: usize = 0;
            var bi: usize = 0;
            while (es - i >= 4) : ({
                i += 4;
                bi += 1;
            }) {
                dst[bi] = (src[i] - base) | ((src[i + 1] - base) << 2) | ((src[i + 2] - base) << 4) | ((src[i + 3] - base) << 6);
            }
            if (i < es) {
                var byte: u8 = 0;
                var sh: u3 = 0;
                while (i < es) : ({
                    i += 1;
                    sh += 2;
                }) byte |= (src[i] - base) << sh;
                dst[bi] = byte;
            }
        }
    }
}

const max_workers: usize = 8;

fn runParallel(n_experts: usize, want_threads: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize, usize) void) void {
    if (want_threads <= 1) {
        body(ctx, 0, n_experts);
        return;
    }
    var threads: [max_workers]std.Thread = undefined;
    var spawned: usize = 0;
    const per = (n_experts + want_threads - 1) / want_threads;
    for (0..want_threads) |ti| {
        const lo = ti * per;
        if (lo >= n_experts) break;
        const hi = @min(lo + per, n_experts);
        threads[spawned] = std.Thread.spawn(.{}, body, .{ ctx, lo, hi }) catch {
            body(ctx, lo, hi);
            continue;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |th| th.join();
}

/// Encode a contiguous `[n_experts, rows, groups]` E8M0 scale bank losslessly into direct-4 codes + raw fallback.
pub fn encodeHost(a: std.mem.Allocator, raw_in: []const u8, n_experts: u32, rows: u32, groups: u32) !Encoded {
    if (n_experts == 0 or rows == 0 or groups == 0) return error.InvalidScaleShape;
    if (n_experts > max_experts) return error.TooManyExperts;
    const expert_scales_u64 = @as(u64, rows) * @as(u64, groups);
    if (expert_scales_u64 > std.math.maxInt(u32)) return error.InvalidScaleShape;
    const expert_scales: u32 = @intCast(expert_scales_u64);
    const total_scales = @as(usize, n_experts) * @as(usize, expert_scales);
    if (raw_in.len != total_scales) return error.InvalidScaleShape;
    const expert_code_bytes: u32 = @intCast((@as(u64, expert_scales) + 3) / 4);

    const bases = try a.alloc(u8, n_experts);
    defer a.free(bases);
    const meta = try a.alloc(u32, n_experts);
    errdefer a.free(meta);

    const want_threads: usize = if (n_experts >= 8 and expert_scales >= 4096)
        @min(@min(std.Thread.getCpuCount() catch 1, max_workers), n_experts)
    else
        1;

    const ClassifyCtx = struct { src: []const u8, es: u32, bases: []u8 };
    runParallel(n_experts, want_threads, ClassifyCtx{ .src = raw_in, .es = expert_scales, .bases = bases }, struct {
        fn f(c: ClassifyCtx, lo: usize, hi: usize) void {
            classifyRange(c.src, c.es, c.bases, lo, hi);
        }
    }.f);

    var n_direct: u32 = 0;
    var n_raw: u32 = 0;
    for (0..n_experts) |e| {
        if (bases[e] != 0) {
            meta[e] = (n_direct << 8) | bases[e];
            n_direct += 1;
        } else {
            meta[e] = meta_flag_raw | n_raw;
            n_raw += 1;
        }
    }

    const codes = try a.alloc(u8, @as(usize, n_direct) * expert_code_bytes);
    errdefer a.free(codes);
    const raw = try a.alloc(u8, @as(usize, n_raw) * expert_scales);
    errdefer a.free(raw);

    const PackCtx = struct { src: []const u8, meta: []const u32, codes: []u8, raw: []u8, es: u32, ecb: u32 };
    runParallel(n_experts, want_threads, PackCtx{ .src = raw_in, .meta = meta, .codes = codes, .raw = raw, .es = expert_scales, .ecb = expert_code_bytes }, struct {
        fn f(c: PackCtx, lo: usize, hi: usize) void {
            packRange(c.src, c.meta, c.codes, c.raw, c.es, c.ecb, lo, hi);
        }
    }.f);

    return .{
        .codes = codes,
        .raw = raw,
        .meta = meta,
        .n_experts = n_experts,
        .rows = rows,
        .groups = groups,
        .expert_scales = expert_scales,
        .expert_code_bytes = expert_code_bytes,
        .n_direct = n_direct,
        .n_raw = n_raw,
    };
}

/// Host reference decoder (bit-exact mirror of `e8m0_unpack.metal` and `dec_moe_fp4_packed_header.metal`).
pub fn decodeHost(enc: *const Encoded, dst_all: []u8) !void {
    const es_u64 = @as(u64, enc.rows) * enc.groups;
    if (enc.expert_scales == 0 or es_u64 != enc.expert_scales) return error.CorruptPackedScales;
    if (enc.expert_code_bytes != @as(u32, @intCast((es_u64 + 3) / 4))) return error.CorruptPackedScales;
    const es: usize = enc.expert_scales;
    const ecb: usize = enc.expert_code_bytes;
    if (dst_all.len != @as(usize, enc.n_experts) * es) return error.InvalidScaleShape;
    if (enc.meta.len != enc.n_experts) return error.CorruptPackedScales;
    if (enc.codes.len != @as(usize, enc.n_direct) * ecb) return error.CorruptPackedScales;
    if (enc.raw.len != @as(usize, enc.n_raw) * es) return error.CorruptPackedScales;

    for (0..enc.n_experts) |e| {
        const dst = dst_all[e * es ..][0..es];
        const mv = enc.meta[e];
        if ((mv & meta_flag_raw) != 0) {
            const raw_idx: usize = mv & 0x7FFF_FFFF;
            if (raw_idx >= enc.n_raw) return error.CorruptPackedScales;
            @memcpy(dst, enc.raw[raw_idx * es ..][0..es]);
        } else {
            const base: u8 = @intCast(mv & 0xFF);
            const direct_idx: usize = mv >> 8;
            if (base < 1 or base > direct_max_exp or direct_idx >= enc.n_direct) return error.CorruptPackedScales;
            const src = enc.codes[direct_idx * ecb ..][0..ecb];
            for (0..es) |p| {
                const code: u8 = (src[p >> 2] >> @as(u3, @intCast((p & 3) * 2))) & 3;
                dst[p] = base + code;
            }
        }
    }
}

/// Pack a `[E, rows, groups]` `uint8` MLX scale array on host into resident `PackedScales` MLX arrays.
/// Returns `null` when `require_savings` is true and packing would not reduce resident bytes.
pub fn packArray(a: std.mem.Allocator, scales: A, s: mlx.mlx_stream, require_savings: bool) !?PackedScales {
    if (scales.ctx == null or mlx.mlx_array_dtype(scales) != .uint8) return error.InvalidScaleShape;
    const sh = mlx.getShape(scales);
    if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[2] <= 0) return error.InvalidScaleShape;
    const n_experts: u32 = @intCast(sh[0]);
    const rows: u32 = @intCast(sh[1]);
    const groups: u32 = @intCast(sh[2]);
    if (n_experts > max_experts) return error.TooManyExperts;
    const expert_scales_u64 = @as(u64, rows) * @as(u64, groups);
    if (expert_scales_u64 > std.math.maxInt(c_int)) return error.InvalidScaleShape;
    const total = std.math.mul(usize, n_experts, @intCast(expert_scales_u64)) catch return error.InvalidScaleShape;

    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, scales, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const ptr = mlx.mlx_array_data_uint8(contig) orelse return error.InvalidScaleShape;

    var enc = try encodeHost(a, ptr[0..total], n_experts, rows, groups);
    defer enc.deinit(a);
    if (require_savings and enc.totalBytes() >= total) return null;
    if (enc.codes.len > std.math.maxInt(c_int) or enc.raw.len > std.math.maxInt(c_int)) return error.InvalidScaleShape;

    const dummy_u8 = [_]u8{0};
    const c_ptr: [*]const u8 = if (enc.codes.len > 0) enc.codes.ptr else &dummy_u8;
    const c_len: c_int = @intCast(@max(1, enc.codes.len));
    const r_ptr: [*]const u8 = if (enc.raw.len > 0) enc.raw.ptr else &dummy_u8;
    const r_len: c_int = @intCast(@max(1, enc.raw.len));

    const codes_arr = mlx.mlx_array_new_data(c_ptr, &[_]c_int{c_len}, 1, .uint8);
    if (codes_arr.ctx == null) return error.OutOfMemory;
    errdefer _ = mlx.mlx_array_free(codes_arr);
    const raw_arr = mlx.mlx_array_new_data(r_ptr, &[_]c_int{r_len}, 1, .uint8);
    if (raw_arr.ctx == null) return error.OutOfMemory;
    errdefer _ = mlx.mlx_array_free(raw_arr);
    const meta_arr = mlx.mlx_array_new_data(enc.meta.ptr, &[_]c_int{@intCast(enc.n_experts)}, 1, .uint32);
    if (meta_arr.ctx == null) return error.OutOfMemory;
    errdefer _ = mlx.mlx_array_free(meta_arr);

    const out: PackedScales = .{
        .codes = codes_arr,
        .raw = raw_arr,
        .meta = meta_arr,
        .n_experts = enc.n_experts,
        .rows = enc.rows,
        .groups = enc.groups,
        .expert_scales = enc.expert_scales,
        .expert_code_bytes = enc.expert_code_bytes,
        .n_direct = enc.n_direct,
        .n_raw = enc.n_raw,
    };
    const arrs = [_]A{ out.codes, out.raw, out.meta };
    const v = mlx.mlx_vector_array_new_data(&arrs, arrs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
    return out;
}

const testing = std.testing;

test "e8m0_pack: direct-4 and raw fallback boundaries round-trip bit-exact on host" {
    const a = testing.allocator;
    const E: u32 = 8;
    const rows: u32 = 17;
    const groups: u32 = 9; // expert_scales = 153 (non-multiple of 4)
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

    var enc = try encodeHost(a, raw, E, rows, groups);
    defer enc.deinit(a);
    // Bar: experts 0, 1, 2, 7 take direct-4; experts 3, 4, 5, 6 take raw fallback; decodeHost recovers every byte.
    try testing.expectEqual(@as(u32, 4), enc.n_direct);
    try testing.expectEqual(@as(u32, 4), enc.n_raw);
    for ([_]usize{ 0, 1, 2, 7 }) |e| try testing.expectEqual(@as(u32, 0), enc.meta[e] & meta_flag_raw);
    for ([_]usize{ 3, 4, 5, 6 }) |e| try testing.expect((enc.meta[e] & meta_flag_raw) != 0);

    const dec = try a.alloc(u8, raw.len);
    defer a.free(dec);
    try decodeHost(&enc, dec);
    try testing.expectEqualSlices(u8, raw, dec);

    // Bar: corrupt meta indices and out-of-range direct bases return CorruptPackedScales.
    enc.meta[0] = (enc.n_direct << 8) | 1;
    try testing.expectError(error.CorruptPackedScales, decodeHost(&enc, dec));
    enc.meta[0] = 0; // base=0 invalid for direct-4
    try testing.expectError(error.CorruptPackedScales, decodeHost(&enc, dec));
    enc.meta[0] = direct_max_exp + 1;
    try testing.expectError(error.CorruptPackedScales, decodeHost(&enc, dec));
    enc.meta[0] = 1;
    enc.meta[3] = meta_flag_raw | enc.n_raw;
    try testing.expectError(error.CorruptPackedScales, decodeHost(&enc, dec));
    enc.meta[3] = meta_flag_raw | 0;
    const saved_ecb = enc.expert_code_bytes;
    enc.expert_code_bytes = 1;
    try testing.expectError(error.CorruptPackedScales, decodeHost(&enc, dec));
    enc.expert_code_bytes = saved_ecb;
}

test "e8m0_pack: parallel encode matches host decode across all-direct, mixed, and all-raw banks" {
    const a = testing.allocator;
    const E: u32 = 16;
    const rows: u32 = 64;
    const groups: u32 = 64; // expert_scales = 4096 -> exercises worker thread path
    const es: usize = rows * groups;
    const raw = try a.alloc(u8, E * es);
    defer a.free(raw);
    const dec = try a.alloc(u8, raw.len);
    defer a.free(dec);

    // All-direct (~75% saving), mixed, and all-raw (0 direct) cases.
    for ([_]u8{ 0, 1, 2 }) |mode| {
        for (0..E) |e| {
            const dst = raw[e * es ..][0..es];
            for (dst, 0..) |*b, i| b.* = switch (mode) {
                0 => @intCast(119 + ((i + e) % 4)),
                1 => if (e % 3 == 0) @intCast(118 + (i % 6)) else @intCast(120 + (i % 4)),
                else => @intCast(115 + (i % 10)),
            };
        }
        var enc = try encodeHost(a, raw, E, rows, groups);
        defer enc.deinit(a);
        try decodeHost(&enc, dec);
        try testing.expectEqualSlices(u8, raw, dec);
        if (mode == 0) {
            try testing.expectEqual(E, enc.n_direct);
            try testing.expectEqual(@as(u32, 0), enc.n_raw);
            try testing.expect(enc.totalBytes() * 3 < raw.len);
        } else if (mode == 2) {
            try testing.expectEqual(@as(u32, 0), enc.n_direct);
            try testing.expectEqual(E, enc.n_raw);
        }
    }
}

test "e8m0_pack: Metal unpack kernel matches raw scales bit-for-bit including non-multiple-of-4 tails and require_savings" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const kern = try buildUnpack();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);

    // Bar: mixed direct-4 + raw bank with tail size 17*9=153 unpacks byte-exact on Metal GPU.
    const E: u32 = 4;
    const rows: u32 = 17;
    const groups: u32 = 9;
    const es: usize = rows * groups;
    const raw_buf = try a.alloc(u8, E * es);
    defer a.free(raw_buf);
    for (0..E) |e| {
        const dst = raw_buf[e * es ..][0..es];
        for (dst, 0..) |*b, i| b.* = if (e < 2) @intCast(119 + (i % 4)) else @intCast(i & 0xFF);
    }
    const raw_arr = mlx.mlx_array_new_data(raw_buf.ptr, &[_]c_int{ E, rows, groups }, 3, .uint8);
    defer _ = mlx.mlx_array_free(raw_arr);
    const ps = (try packArray(a, raw_arr, s, true)) orelse return error.ExpectedPacked;
    defer ps.free();
    const unpacked = try unpackToArray(kern, ps, s);
    defer _ = mlx.mlx_array_free(unpacked);
    try mlx.check(mlx.mlx_array_eval(unpacked));
    try testing.expectEqualSlices(u8, raw_buf, mlx.mlx_array_data_uint8(unpacked).?[0..raw_buf.len]);

    // Bar: an all-raw bank does not save bytes, so require_savings=true returns null.
    const no_save_buf = try a.alloc(u8, 2 * es);
    defer a.free(no_save_buf);
    for (no_save_buf, 0..) |*b, i| b.* = @intCast(i & 0xFF);
    const no_save_arr = mlx.mlx_array_new_data(no_save_buf.ptr, &[_]c_int{ 2, rows, groups }, 3, .uint8);
    defer _ = mlx.mlx_array_free(no_save_arr);
    try testing.expect((try packArray(a, no_save_arr, s, true)) == null);
}
