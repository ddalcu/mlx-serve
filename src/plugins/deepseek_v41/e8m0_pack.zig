//! Lossless 2-bit + escape packing for MXFP4 E8M0 expert scale banks (`uint8 [E, rows, groups]`).
//! Per expert, the three most frequent exponents occupy codes 0..2 in a packed `u32` LUT; code 3
//! indexes a sorted per-block escape table `(local_pos << 8) | exponent`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };

pub const UNPACK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/e8m0_unpack.metal");
pub const UNPACK_INS = [_][*:0]const u8{ "codes", "lut", "offsets", "escapes" };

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
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BLOCKS_PER_EXPERT", @intCast(ps.blocks_per_expert)));
    const ins = [_]A{ ps.codes, ps.lut, ps.offsets, ps.escapes };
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

/// Scales per escape directory block (power of two; local_pos fits in 12 bits).
pub const block_shift: u5 = 12;
pub const block_scales: u32 = @as(u32, 1) << block_shift;
pub const block_mask: u32 = block_scales - 1;
/// Bit 24 of `lut[e]` marks an outlier expert stored as raw little-endian bytes inside `escapes`.
pub const lut_flag_raw: u32 = 0x0100_0000;
/// Minimum scales per expert before the per-expert raw fallback triggers (1 full block).
pub const raw_min_scales: u32 = block_scales;
/// Escape-rate threshold (`> 1%`) above which an expert falls back to raw storage to avoid binary-search divergence.
pub const raw_escape_num: u64 = 1;
pub const raw_escape_den: u64 = 100;

/// Host-side packed representation of an `[E, rows, groups]` E8M0 scale bank.
pub const Encoded = struct {
    n_experts: u32,
    rows: u32,
    groups: u32,
    expert_scales: u32,
    expert_code_bytes: u32,
    blocks_per_expert: u32,
    codes: []u8,
    lut: []u32,
    offsets: []u32,
    escapes: []u32,

    pub fn deinit(self: *Encoded, a: std.mem.Allocator) void {
        a.free(self.codes);
        a.free(self.lut);
        a.free(self.offsets);
        a.free(self.escapes);
    }

    /// Total payload bytes across codes, per-expert LUT, block offsets, and escapes.
    pub fn totalBytes(self: *const Encoded) usize {
        return self.codes.len + self.lut.len * @sizeOf(u32) + self.offsets.len * @sizeOf(u32) + self.escapes.len * @sizeOf(u32);
    }
};

/// Resident MLX arrays holding a packed `[E, rows, groups]` E8M0 scale bank.
pub const PackedScales = struct {
    codes: A, // uint8 [E, expert_code_bytes]
    lut: A, // uint32 [E]
    offsets: A, // uint32 [E * blocks_per_expert + 1]
    escapes: A, // uint32 [max(1, total_escapes)]
    n_experts: u32,
    rows: u32,
    groups: u32,
    expert_scales: u32,
    expert_code_bytes: u32,
    blocks_per_expert: u32,
    total_escapes: u32,

    pub fn free(self: PackedScales) void {
        inline for (.{ self.codes, self.lut, self.offsets, self.escapes }) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x);
        }
    }

    pub fn packedBytes(self: PackedScales) u64 {
        const c_bytes = @as(u64, self.n_experts) * self.expert_code_bytes;
        const l_bytes = @as(u64, self.n_experts) * @sizeOf(u32);
        const o_bytes = (@as(u64, self.n_experts) * self.blocks_per_expert + 1) * @sizeOf(u32);
        const e_bytes = @as(u64, @max(1, self.total_escapes)) * @sizeOf(u32);
        return c_bytes + l_bytes + o_bytes + e_bytes;
    }

    /// One-expert view for Metal decode bindings so MLX bills a small array per dispatch while the
    /// underlying buffer pointer still addresses all experts.
    pub fn oneExpertView(self: PackedScales, s: mlx.mlx_stream) !PackedScales {
        var out = self;
        var cv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&cv, self.codes, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, @intCast(self.expert_code_bytes) }, 2, &[_]c_int{ 1, 1 }, 2, s));
        errdefer _ = mlx.mlx_array_free(cv);
        var lv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&lv, self.lut, &[_]c_int{0}, 1, &[_]c_int{1}, 1, &[_]c_int{1}, 1, s));
        errdefer _ = mlx.mlx_array_free(lv);
        var ov = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&ov, self.offsets, &[_]c_int{0}, 1, &[_]c_int{@intCast(self.blocks_per_expert + 1)}, 1, &[_]c_int{1}, 1, s));
        errdefer _ = mlx.mlx_array_free(ov);
        var ev = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&ev, self.escapes, &[_]c_int{0}, 1, &[_]c_int{1}, 1, &[_]c_int{1}, 1, s));
        out.codes = cv;
        out.lut = lv;
        out.offsets = ov;
        out.escapes = ev;
        return out;
    }
};

/// Top-3 exponents from a 256-bin histogram; ties break to the lower exponent byte.
fn top3(hist: *const [256]u32) [3]u8 {
    var best_v = [3]u8{ 0, 0, 0 };
    var best_c = [3]u32{ 0, 0, 0 };
    for (hist.*, 0..) |cnt, val| {
        if (cnt == 0) continue;
        const v: u8 = @intCast(val);
        if (cnt > best_c[0]) {
            best_c[2] = best_c[1];
            best_v[2] = best_v[1];
            best_c[1] = best_c[0];
            best_v[1] = best_v[0];
            best_c[0] = cnt;
            best_v[0] = v;
        } else if (cnt > best_c[1]) {
            best_c[2] = best_c[1];
            best_v[2] = best_v[1];
            best_c[1] = cnt;
            best_v[1] = v;
        } else if (cnt > best_c[2]) {
            best_c[2] = cnt;
            best_v[2] = v;
        }
    }
    return best_v;
}

const max_encode_workers: usize = 16;

fn encodePass1Range(
    raw: []const u8,
    lut: []u32,
    esc_words: []u32,
    expert_scales: u32,
    expert_code_bytes: u32,
    e_start: usize,
    e_end: usize,
) void {
    for (e_start..e_end) |e| {
        const src = raw[e * expert_scales ..][0..expert_scales];
        var hist: [256]u32 = @splat(0);
        for (src) |b| hist[b] += 1;
        const t = top3(&hist);
        var covered: u32 = hist[t[0]];
        if (t[1] != t[0]) covered += hist[t[1]];
        if (t[2] != t[0] and t[2] != t[1]) covered += hist[t[2]];
        const esc_count: u32 = expert_scales - covered;
        if (expert_scales >= raw_min_scales and @as(u64, esc_count) * raw_escape_den > @as(u64, expert_scales) * raw_escape_num) {
            lut[e] = lut_flag_raw;
            esc_words[e] = expert_code_bytes;
        } else {
            lut[e] = @as(u32, t[0]) | (@as(u32, t[1]) << 8) | (@as(u32, t[2]) << 16);
            esc_words[e] = esc_count;
        }
    }
}

fn encodePass2Range(
    raw: []const u8,
    codes: []u8,
    lut: []const u32,
    offsets: []u32,
    escapes: []u32,
    esc_bases: []const u32,
    expert_scales: u32,
    expert_code_bytes: u32,
    blocks_per_expert: u32,
    e_start: usize,
    e_end: usize,
) void {
    for (e_start..e_end) |e| {
        const src = raw[e * expert_scales ..][0..expert_scales];
        const dst = codes[e * expert_code_bytes ..][0..expert_code_bytes];
        const lv = lut[e];
        const blk_base = e * blocks_per_expert;
        var esc_at: u32 = esc_bases[e];
        if ((lv & lut_flag_raw) != 0) {
            @memset(dst, 0);
            const raw_base = esc_at;
            var p: u32 = 0;
            while (p + 4 <= expert_scales) : (p += 4) {
                escapes[esc_at] = @as(u32, src[p]) |
                    (@as(u32, src[p + 1]) << 8) |
                    (@as(u32, src[p + 2]) << 16) |
                    (@as(u32, src[p + 3]) << 24);
                esc_at += 1;
            }
            if (p < expert_scales) {
                var word: u32 = 0;
                var sh: u5 = 0;
                while (p < expert_scales) : ({
                    p += 1;
                    sh += 8;
                }) {
                    word |= @as(u32, src[p]) << sh;
                }
                escapes[esc_at] = word;
                esc_at += 1;
            }
            offsets[blk_base] = raw_base;
            for (1..blocks_per_expert) |blk| offsets[blk_base + blk] = esc_at;
            continue;
        }
        const v0: u8 = @intCast(lv & 0xFF);
        const v1: u8 = @intCast((lv >> 8) & 0xFF);
        const v2: u8 = @intCast((lv >> 16) & 0xFF);
        var map: [256]u8 = @splat(3);
        map[v2] = 2;
        map[v1] = 1;
        map[v0] = 0;

        var p: u32 = 0;
        var blk: u32 = 0;
        while (p < expert_scales) : (blk += 1) {
            offsets[blk_base + blk] = esc_at;
            const end = @min(p + block_scales, expert_scales);
            var i: u32 = p;
            while (i + 4 <= end) : (i += 4) {
                const b0 = src[i];
                const b1 = src[i + 1];
                const b2 = src[i + 2];
                const b3 = src[i + 3];
                const c0 = map[b0];
                const c1 = map[b1];
                const c2 = map[b2];
                const c3 = map[b3];
                dst[i >> 2] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
                if (c0 == 3 or c1 == 3 or c2 == 3 or c3 == 3) {
                    if (c0 == 3) {
                        escapes[esc_at] = ((i & block_mask) << 8) | b0;
                        esc_at += 1;
                    }
                    if (c1 == 3) {
                        escapes[esc_at] = (((i + 1) & block_mask) << 8) | b1;
                        esc_at += 1;
                    }
                    if (c2 == 3) {
                        escapes[esc_at] = (((i + 2) & block_mask) << 8) | b2;
                        esc_at += 1;
                    }
                    if (c3 == 3) {
                        escapes[esc_at] = (((i + 3) & block_mask) << 8) | b3;
                        esc_at += 1;
                    }
                }
            }
            if (i < end) {
                var packed_byte: u8 = 0;
                var lane: u3 = 0;
                while (i < end) : ({
                    i += 1;
                    lane += 1;
                }) {
                    const b = src[i];
                    const c = map[b];
                    packed_byte |= c << (@as(u3, lane) * 2);
                    if (c == 3) {
                        escapes[esc_at] = ((i & block_mask) << 8) | b;
                        esc_at += 1;
                    }
                }
                dst[(end - 1) >> 2] = packed_byte;
            }
            p = end;
        }
    }
}

/// Losslessly encode a contiguous `[n_experts, rows, groups]` E8M0 byte slice.
pub fn encodeHost(a: std.mem.Allocator, raw: []const u8, n_experts: u32, rows: u32, groups: u32) !Encoded {
    const workers: usize = if (n_experts >= 8 and raw.len >= 512 * 1024)
        @min(@min(n_experts, max_encode_workers), @max(1, std.Thread.getCpuCount() catch 1))
    else
        1;
    return encodeHostWorkers(a, raw, n_experts, rows, groups, workers);
}

fn encodeHostWorkers(a: std.mem.Allocator, raw: []const u8, n_experts: u32, rows: u32, groups: u32, req_workers: usize) !Encoded {
    if (n_experts == 0 or rows == 0 or groups == 0) return error.InvalidScaleShape;
    const expert_scales_u64 = @as(u64, rows) * groups;
    if (expert_scales_u64 > std.math.maxInt(u32)) return error.ScaleShapeOverflow;
    const total_u64 = @as(u64, n_experts) * expert_scales_u64;
    if (raw.len != total_u64) return error.InvalidScaleLength;

    const expert_scales: u32 = @intCast(expert_scales_u64);
    const expert_code_bytes: u32 = @intCast((expert_scales_u64 + 3) / 4);
    const blocks_per_expert: u32 = @intCast((expert_scales_u64 + block_scales - 1) / block_scales);
    const total_blocks_u64 = @as(u64, n_experts) * blocks_per_expert;
    if (total_blocks_u64 >= std.math.maxInt(u32)) return error.ScaleShapeOverflow;

    const codes = try a.alloc(u8, @as(usize, n_experts) * expert_code_bytes);
    errdefer a.free(codes);
    const lut = try a.alloc(u32, n_experts);
    errdefer a.free(lut);
    const offsets = try a.alloc(u32, @intCast(total_blocks_u64 + 1));
    errdefer a.free(offsets);

    const esc_words = try a.alloc(u32, n_experts);
    defer a.free(esc_words);
    const esc_bases = try a.alloc(u32, n_experts);
    defer a.free(esc_bases);

    const workers: usize = @min(@min(@as(usize, n_experts), max_encode_workers), @max(1, req_workers));
    const chunk: usize = (n_experts + workers - 1) / workers;

    // Pass 1: per-expert histogram, LUT (or raw fallback for high-escape outliers), and exact payload size.
    if (workers <= 1) {
        encodePass1Range(raw, lut, esc_words, expert_scales, expert_code_bytes, 0, n_experts);
    } else {
        var threads: [max_encode_workers]?std.Thread = @splat(null);
        var w: usize = 0;
        while (w + 1 < workers) : (w += 1) {
            const lo = w * chunk;
            if (lo >= n_experts) break;
            const hi = @min(lo + chunk, n_experts);
            threads[w] = std.Thread.spawn(.{}, encodePass1Range, .{ raw, lut, esc_words, expert_scales, expert_code_bytes, lo, hi }) catch blk: {
                encodePass1Range(raw, lut, esc_words, expert_scales, expert_code_bytes, lo, hi);
                break :blk null;
            };
        }
        const tail_lo = (workers - 1) * chunk;
        if (tail_lo < n_experts) encodePass1Range(raw, lut, esc_words, expert_scales, expert_code_bytes, tail_lo, n_experts);
        for (threads) |maybe_t| if (maybe_t) |t| t.join();
    }

    var total_escapes: u64 = 0;
    for (0..n_experts) |e| {
        if (total_escapes > std.math.maxInt(u32)) return error.ScaleShapeOverflow;
        esc_bases[e] = @intCast(total_escapes);
        total_escapes += esc_words[e];
    }
    if (total_escapes > std.math.maxInt(u32)) return error.ScaleShapeOverflow;

    const escapes = try a.alloc(u32, @intCast(total_escapes));
    errdefer a.free(escapes);

    // Pass 2: pack 2-bit codes and sorted per-block escape entries (or raw words for outlier experts).
    if (workers <= 1) {
        encodePass2Range(raw, codes, lut, offsets, escapes, esc_bases, expert_scales, expert_code_bytes, blocks_per_expert, 0, n_experts);
    } else {
        var threads: [max_encode_workers]?std.Thread = @splat(null);
        var w: usize = 0;
        while (w + 1 < workers) : (w += 1) {
            const lo = w * chunk;
            if (lo >= n_experts) break;
            const hi = @min(lo + chunk, n_experts);
            threads[w] = std.Thread.spawn(.{}, encodePass2Range, .{ raw, codes, lut, offsets, escapes, esc_bases, expert_scales, expert_code_bytes, blocks_per_expert, lo, hi }) catch blk: {
                encodePass2Range(raw, codes, lut, offsets, escapes, esc_bases, expert_scales, expert_code_bytes, blocks_per_expert, lo, hi);
                break :blk null;
            };
        }
        const tail_lo = (workers - 1) * chunk;
        if (tail_lo < n_experts) encodePass2Range(raw, codes, lut, offsets, escapes, esc_bases, expert_scales, expert_code_bytes, blocks_per_expert, tail_lo, n_experts);
        for (threads) |maybe_t| if (maybe_t) |t| t.join();
    }
    offsets[offsets.len - 1] = @intCast(total_escapes);

    return .{
        .n_experts = n_experts,
        .rows = rows,
        .groups = groups,
        .expert_scales = expert_scales,
        .expert_code_bytes = expert_code_bytes,
        .blocks_per_expert = blocks_per_expert,
        .codes = codes,
        .lut = lut,
        .offsets = offsets,
        .escapes = escapes,
    };
}

/// Scalar reference decoder matching the Metal lookup algorithm (bounded binary search on code 3).
pub fn decodeHost(enc: *const Encoded, out: []u8) !void {
    const total = @as(usize, enc.n_experts) * enc.expert_scales;
    if (out.len != total) return error.InvalidScaleLength;
    if (enc.codes.len != @as(usize, enc.n_experts) * enc.expert_code_bytes) return error.CorruptPackedScales;
    if (enc.lut.len != enc.n_experts) return error.CorruptPackedScales;
    if (enc.offsets.len != @as(usize, enc.n_experts) * enc.blocks_per_expert + 1) return error.CorruptPackedScales;

    for (0..enc.n_experts) |e| {
        const src = enc.codes[e * enc.expert_code_bytes ..][0..enc.expert_code_bytes];
        const dst = out[e * enc.expert_scales ..][0..enc.expert_scales];
        const lv = enc.lut[e];
        const blk_base = e * enc.blocks_per_expert;
        if ((lv & lut_flag_raw) != 0) {
            const raw_base = enc.offsets[blk_base];
            if (@as(u64, raw_base) + enc.expert_code_bytes > enc.escapes.len) return error.CorruptPackedScales;
            for (0..enc.expert_scales) |pu| {
                const p: u32 = @intCast(pu);
                const word = enc.escapes[raw_base + (p >> 2)];
                dst[p] = @intCast((word >> @as(u5, @intCast((p & 3) * 8))) & 0xFF);
            }
            continue;
        }
        for (0..enc.expert_scales) |pu| {
            const p: u32 = @intCast(pu);
            const code: u5 = @intCast((src[p >> 2] >> @as(u3, @intCast((p & 3) * 2))) & 3);
            if (code < 3) {
                dst[p] = @intCast((lv >> (code * 8)) & 0xFF);
            } else {
                const blk = blk_base + (p >> block_shift);
                var lo = enc.offsets[blk];
                var hi = enc.offsets[blk + 1];
                if (lo > hi or hi > enc.escapes.len) return error.CorruptPackedScales;
                const want: u32 = p & block_mask;
                var found: ?u8 = null;
                while (lo < hi) {
                    const mid = lo + ((hi - lo) >> 1);
                    const entry = enc.escapes[mid];
                    const pos = entry >> 8;
                    if (pos == want) {
                        found = @intCast(entry & 0xFF);
                        break;
                    } else if (pos < want) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                dst[p] = found orelse return error.CorruptPackedScales;
            }
        }
    }
}

/// Evaluate and losslessly pack a 3-D `uint8 [E, rows, groups]` MLX scale array.
/// Returns `null` if `require_savings` is true and the packed form is not smaller than raw.
pub fn packArray(a: std.mem.Allocator, scales: A, s: mlx.mlx_stream, require_savings: bool) !?PackedScales {
    if (scales.ctx == null or mlx.mlx_array_dtype(scales) != .uint8) return null;
    const sh = mlx.getShape(scales);
    if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[2] <= 0) return null;
    const n_experts: u32 = @intCast(sh[0]);
    const rows: u32 = @intCast(sh[1]);
    const groups: u32 = @intCast(sh[2]);

    // Ensure contiguous row-major storage before reading raw bytes.
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, scales, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const total = @as(usize, n_experts) * rows * groups;
    const raw = (mlx.mlx_array_data_uint8(contig) orelse return error.NoData)[0..total];

    var enc = try encodeHost(a, raw, n_experts, rows, groups);
    defer enc.deinit(a);
    const dummy_esc_bytes: usize = if (enc.escapes.len == 0) @sizeOf(u32) else 0;
    if (require_savings and enc.totalBytes() + dummy_esc_bytes >= raw.len) return null;

    const codes_arr = mlx.mlx_array_new_data(enc.codes.ptr, &[_]c_int{ @intCast(n_experts), @intCast(enc.expert_code_bytes) }, 2, .uint8);
    if (codes_arr.ctx == null) return error.OutOfMemory;
    errdefer _ = mlx.mlx_array_free(codes_arr);
    const lut_arr = mlx.mlx_array_new_data(enc.lut.ptr, &[_]c_int{@intCast(n_experts)}, 1, .uint32);
    if (lut_arr.ctx == null) return error.OutOfMemory;
    errdefer _ = mlx.mlx_array_free(lut_arr);
    const off_arr = mlx.mlx_array_new_data(enc.offsets.ptr, &[_]c_int{@intCast(enc.offsets.len)}, 1, .uint32);
    if (off_arr.ctx == null) return error.OutOfMemory;
    errdefer _ = mlx.mlx_array_free(off_arr);
    const dummy = [_]u32{0};
    const esc_ptr: [*]const u32 = if (enc.escapes.len > 0) enc.escapes.ptr else &dummy;
    const esc_len: c_int = @intCast(@max(1, enc.escapes.len));
    const esc_arr = mlx.mlx_array_new_data(esc_ptr, &[_]c_int{esc_len}, 1, .uint32);
    if (esc_arr.ctx == null) return error.OutOfMemory;
    errdefer _ = mlx.mlx_array_free(esc_arr);

    return .{
        .codes = codes_arr,
        .lut = lut_arr,
        .offsets = off_arr,
        .escapes = esc_arr,
        .n_experts = n_experts,
        .rows = rows,
        .groups = groups,
        .expert_scales = enc.expert_scales,
        .expert_code_bytes = enc.expert_code_bytes,
        .blocks_per_expert = enc.blocks_per_expert,
        .total_escapes = @intCast(enc.escapes.len),
    };
}

// ── tests ──

const testing = std.testing;

test "dsv41 e8m0_pack: round-trip covers all 256 exponents, zero escapes, all escapes, and non-4-divisible TP tails" {
    const a = testing.allocator;
    const Case = struct { e: u32, r: u32, g: u32 };
    // Bar: full-width GU/down, TP2/4/8 tails (groups 18, 9), and multi-block experts (>4096 scales).
    for ([_]Case{
        .{ .e = 3, .r = 17, .g = 9 },
        .{ .e = 2, .r = 257, .g = 18 },
        .{ .e = 2, .r = 64, .g = 72 },
        .{ .e = 2, .r = 64, .g = 160 },
    }) |cs| {
        const total = @as(usize, cs.e) * cs.r * cs.g;
        const raw = try a.alloc(u8, total);
        defer a.free(raw);
        const dec = try a.alloc(u8, total);
        defer a.free(dec);

        // Pattern 1: zero escapes (only 3 distinct values, including 0x00 and 0xFF).
        for (raw, 0..) |*b, i| b.* = switch (i % 3) {
            0 => 0x00,
            1 => 127,
            else => 0xFF,
        };
        var enc = try encodeHost(a, raw, cs.e, cs.r, cs.g);
        defer enc.deinit(a);
        try testing.expectEqual(@as(usize, 0), enc.escapes.len);
        try decodeHost(&enc, dec);
        try testing.expectEqualSlices(u8, raw, dec);

        // Pattern 2: all 256 exponent values cycling uniformly (high escape rate across block boundaries).
        for (raw, 0..) |*b, i| b.* = @intCast(i & 0xFF);
        var enc2 = try encodeHost(a, raw, cs.e, cs.r, cs.g);
        defer enc2.deinit(a);
        try testing.expect(enc2.escapes.len > 0);
        try decodeHost(&enc2, dec);
        try testing.expectEqualSlices(u8, raw, dec);

        // Pattern 3: constant single value (LUT has 1 active entry, 0 escapes).
        @memset(raw, 125);
        var enc3 = try encodeHost(a, raw, cs.e, cs.r, cs.g);
        defer enc3.deinit(a);
        try testing.expectEqual(@as(usize, 0), enc3.escapes.len);
        try decodeHost(&enc3, dec);
        try testing.expectEqualSlices(u8, raw, dec);
    }
}

test "dsv41 e8m0_pack: malformed escape offsets or missing escape entry are rejected cleanly" {
    const a = testing.allocator;
    const raw = [_]u8{ 10, 10, 11, 12, 99, 10, 10, 10 };
    var enc = try encodeHost(a, &raw, 1, 2, 4);
    defer enc.deinit(a);
    try testing.expectEqual(@as(usize, 1), enc.escapes.len);
    var out: [8]u8 = undefined;

    // Bar: inverted block range returns CorruptPackedScales rather than OOB access.
    enc.offsets[0] = 2;
    try testing.expectError(error.CorruptPackedScales, decodeHost(&enc, &out));
    enc.offsets[0] = 0;

    // Bar: out-of-range block end returns CorruptPackedScales.
    enc.offsets[1] = 2;
    try testing.expectError(error.CorruptPackedScales, decodeHost(&enc, &out));
    enc.offsets[1] = 1;

    // Bar: missing escape position for a code-3 slot returns CorruptPackedScales.
    enc.escapes[0] = (0 << 8) | 99;
    try testing.expectError(error.CorruptPackedScales, decodeHost(&enc, &out));

    // Bar: mixed multi-block bank keeps low-escape expert compressed and flips >1% outlier to raw fallback.
    const mix_raw = try a.alloc(u8, 2 * 64 * 72);
    defer a.free(mix_raw);
    const per = 64 * 72;
    for (mix_raw[0..per], 0..) |*b, i| b.* = if (i % 500 == 0) 110 else @as(u8, 120 + @as(u8, @intCast(i % 3)));
    for (mix_raw[per..], 0..) |*b, i| b.* = if (i % 10 == 0) @intCast(100 + (i % 30)) else @as(u8, 120 + @as(u8, @intCast(i % 3)));
    var mix_enc = try encodeHost(a, mix_raw, 2, 64, 72);
    defer mix_enc.deinit(a);
    try testing.expectEqual(@as(u32, 0), mix_enc.lut[0] & lut_flag_raw);
    try testing.expect((mix_enc.lut[1] & lut_flag_raw) != 0);
    const mix_dec = try a.alloc(u8, mix_raw.len);
    defer a.free(mix_dec);
    try decodeHost(&mix_enc, mix_dec);
    try testing.expectEqualSlices(u8, mix_raw, mix_dec);
    mix_enc.offsets[mix_enc.blocks_per_expert] = @intCast(mix_enc.escapes.len);
    try testing.expectError(error.CorruptPackedScales, decodeHost(&mix_enc, mix_dec));
}

test "dsv41 e8m0_pack: parallel worker encoding is bit-identical to single-threaded encoding" {
    const a = testing.allocator;
    const n_exp: u32 = 17;
    const rows: u32 = 257;
    const groups: u32 = 18;
    const per: usize = @as(usize, rows) * groups;
    const raw = try a.alloc(u8, @as(usize, n_exp) * per);
    defer a.free(raw);
    for (0..n_exp) |e| {
        const dst = raw[e * per ..][0..per];
        for (dst, 0..) |*b, i| {
            b.* = if (e % 5 == 0 and i % 11 == 0)
                @intCast((i * 13 + e * 7) & 0xFF)
            else if (i % 701 == 0)
                @intCast(100 + (e % 20))
            else
                @intCast(120 + ((i + e) % 3));
        }
    }
    // Bar: multi-worker encode matches 1-worker encode byte for byte across mixed compressed and raw-outlier experts.
    var s1 = try encodeHostWorkers(a, raw, n_exp, rows, groups, 1);
    defer s1.deinit(a);
    var s4 = try encodeHostWorkers(a, raw, n_exp, rows, groups, 4);
    defer s4.deinit(a);
    try testing.expectEqualSlices(u8, s1.codes, s4.codes);
    try testing.expectEqualSlices(u32, s1.lut, s4.lut);
    try testing.expectEqualSlices(u32, s1.offsets, s4.offsets);
    try testing.expectEqualSlices(u32, s1.escapes, s4.escapes);
}

test "dsv41 e8m0_pack: packArray declines incompressible banks when require_savings is set" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const total: usize = 2 * 64 * 32;
    const raw = try a.alloc(u8, total);
    defer a.free(raw);
    for (raw, 0..) |*b, i| b.* = @intCast(i & 0xFF);
    const arr = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ 2, 64, 32 }, 3, .uint8);
    defer _ = mlx.mlx_array_free(arr);
    // Bar: uniform 256-value scales expand past raw size and must be declined under require_savings.
    try testing.expect((try packArray(a, arr, s, true)) == null);
    var forced = (try packArray(a, arr, s, false)) orelse return error.ExpectedPacked;
    defer forced.free();
    try testing.expect(forced.packedBytes() >= total);
}

test "dsv41 e8m0_pack: Metal unpack kernel matches raw uint8 scales byte for byte across tails and escapes" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const kern = try buildUnpack();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);

    const Case = struct { e: u32, r: u32, g: u32 };
    // Bar: GPU unpack matches CPU bytes on TP8 tails (g=9), TP4 tails (g=18), multi-block experts, and 0/many escapes.
    for ([_]Case{
        .{ .e = 3, .r = 17, .g = 9 },
        .{ .e = 2, .r = 257, .g = 18 },
        .{ .e = 2, .r = 128, .g = 72 },
    }) |cs| {
        const total = @as(usize, cs.e) * cs.r * cs.g;
        const raw = try a.alloc(u8, total);
        defer a.free(raw);
        for (0..2) |pat| {
            for (raw, 0..) |*b, i| {
                b.* = if (pat == 0)
                    @as(u8, switch (i % 3) {
                        0 => 0x00,
                        1 => 127,
                        else => 0xFF,
                    })
                else if (i % 19 == 0)
                    @intCast((i * 7 + 13) & 0xFF)
                else
                    @as(u8, 125 + @as(u8, @intCast(i % 3)));
            }
            const arr = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ @intCast(cs.e), @intCast(cs.r), @intCast(cs.g) }, 3, .uint8);
            defer _ = mlx.mlx_array_free(arr);
            const ps = (try packArray(a, arr, s, false)) orelse return error.ExpectedPacked;
            defer ps.free();
            const got = try unpackToArray(kern, ps, s);
            defer _ = mlx.mlx_array_free(got);
            try mlx.check(mlx.mlx_array_eval(got));
            const got_bytes = (mlx.mlx_array_data_uint8(got) orelse return error.NoData)[0..total];
            try testing.expectEqualSlices(u8, raw, got_bytes);
        }
    }
}
