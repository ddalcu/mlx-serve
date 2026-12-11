//! QSA attention for ONE decode token over dense bf16 KV: the indexer's sorted block picks go
//! straight to a split pass and a merge pass, with no mask, gather or SDPA between them.
//!
//! Split pass: a simdgroup owns one q head and `CH` of the visible keys, eight keys at a time with
//! the head dim spread over the lanes. The eight partial dots reduce in one butterfly that leaves
//! key `lane >> 2` on lanes `4k..4k+3` (9 shuffles, not 8 x 5). More heads per simdgroup lose to
//! register pressure.
const std = @import("std");
const kernelSource = @import("../../../../mlx/kernels.zig").source;
const mlx = @import("../../../../mlx/ffi.zig");

const CH: c_int = 32; // visible keys per simdgroup, a multiple of 8 and of RATIO
const BD: c_int = 256;
/// Max draft rows past `dead_end` that `attendPlaced` serves; wider placements decline to the mask arm.
pub const MAX_PLACED_PAST_DEAD: c_int = 16;

pub const HEADER = kernelSource("kernels/attention/qsa_decode_header.metal");

pub const PARTS_SOURCE = kernelSource("kernels/attention/qsa_decode_parts.metal");
pub const PARTS_SLOTS_SOURCE = kernelSource("kernels/attention/qsa_decode_parts_slots.metal");
pub const SLOTS_MAX: usize = 12;
pub const SLOTS_CH: c_int = 128;
pub const SLOTS_TG_BYTES: usize = 8 * 32 * 16 * 2;
pub const PARTS_SLOTS_INPUTS: [28][*:0]const u8 = blk: {
    var nm: [28][*:0]const u8 = undefined;
    nm[0..3].* = .{ "q", "scl", "blocks" };
    for (0..SLOTS_MAX) |i| {
        nm[3 + 2 * i] = std.fmt.comptimePrint("k{d}", .{i});
        nm[4 + 2 * i] = std.fmt.comptimePrint("v{d}", .{i});
    }
    nm[27] = "meta";
    break :blk nm;
};

// One threadgroup a head. An empty split writes l = 0, the skip flag.
pub const MERGE_SOURCE = kernelSource("kernels/attention/qsa_decode_merge.metal");

var parts_kernel: ?mlx.mlx_fast_metal_kernel = null;
var parts_slots_kernel: ?mlx.mlx_fast_metal_kernel = null;
var merge_kernel: ?mlx.mlx_fast_metal_kernel = null;
var zero_place_arr: ?mlx.mlx_array = null;

const Key = struct { n: c_int, hq: c_int, hk: c_int, kb: c_int, ratio: c_int, ns: c_int, ch: c_int, placed: c_int };
const Cfgs = struct { key: Key, parts: mlx.mlx_fast_metal_kernel_config, merge: mlx.mlx_fast_metal_kernel_config };
var decode_cfgs: [16]?Cfgs = @splat(null);
var decode_cfgs_next: usize = 0;

fn newKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    // K/V are cache views: the kernel reads their strides.
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, HEADER, false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn configsFor(key: Key) !Cfgs {
    for (decode_cfgs) |slot| if (slot) |c| {
        if (std.meta.eql(c.key, key)) return c;
    };
    const ns = key.ns;
    const gqa = @divExact(key.hq, key.hk);
    const parts = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ key.n * key.hq, ns, BD }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ key.n * key.hq, ns, 2 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(parts, ns * gqa * 32, key.hk, key.n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(parts, gqa * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(parts, "T", .bfloat16));
    inline for (.{ .{ "GQA", gqa }, .{ "KB", key.kb }, .{ "RATIO", key.ratio }, .{ "CH", key.ch }, .{ "NS", ns } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(parts, kv[0], kv[1]));
    }
    if (key.n == 1) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(parts, "PLACED", key.placed));
    }
    const merge = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(merge);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(merge, &[_]c_int{ key.n, key.hq, 1, BD }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(merge, BD * key.n * key.hq, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(merge, BD, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(merge, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(merge, "NS", ns));
    const idx = decode_cfgs_next % decode_cfgs.len;
    decode_cfgs_next +%= 1;
    if (decode_cfgs[idx]) |old| {
        _ = mlx.mlx_fast_metal_kernel_config_free(old.parts);
        _ = mlx.mlx_fast_metal_kernel_config_free(old.merge);
    }
    const built: Cfgs = .{ .key = key, .parts = parts, .merge = merge };
    decode_cfgs[idx] = built;
    return built;
}

/// `[1, Hq, 1, 256]` bf16 attention of one query row `q` over the keys `blocks` `[1, 1, kb]` int32
/// selects (RATIO tokens each) plus the incomplete tail; `k`/`v` are the dense cache views
/// `[1, Hk, kv, 256]`. Null when the geometry is outside the kernel's set (the caller keeps its arm).
pub fn attend(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32) !?mlx.mlx_array {
    return attendInner(s, q, k, v, blocks, ratio, attn_scale, null, 0, 0);
}

/// Placed MTP-head twin of `attend`: excludes dead history rows `[live_end, dead_end)` from the
/// tail while attending the `blocks` picked below `floor(live_end / ratio)` plus live tail rows.
/// `max_dead` bounds `dead_end - live_end` (e.g. `mtp.MAX_DEPTH`) so the split count covers the
/// full tail `(ratio - 1) + max_dead + (kv - dead_end)` for any supported `ratio`.
pub fn attendPlaced(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32, live_end: mlx.mlx_array, dead_end: c_int, max_dead: c_int) !?mlx.mlx_array {
    return attendInner(s, q, k, v, blocks, ratio, attn_scale, live_end, dead_end, max_dead);
}

/// Split count for cooperative multi-slot decode (`SLOTS_CH = 128`).
pub fn slotsSplits(kb: c_int, ratio: c_int) c_int {
    return @divTrunc(kb * ratio + ratio - 1 + SLOTS_CH - 1, SLOTS_CH);
}

/// Split count for placed decode with `kb` picks of `ratio` keys and up to `max_dead` dead rows.
pub fn placedSplits(kb: c_int, ratio: c_int, max_dead: c_int) c_int {
    const max_tail = (ratio - 1) + max_dead + MAX_PLACED_PAST_DEAD;
    return @divTrunc(kb * ratio + max_tail + CH - 1, CH);
}

fn attendInner(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32, live_end_opt: ?mlx.mlx_array, dead_end: c_int, max_dead: c_int) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or q.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(k) != .bfloat16 or mlx.mlx_array_dtype(v) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(blocks) != .int32) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const bs = mlx.getShape(blocks);
    if (!std.mem.eql(c_int, ks, mlx.getShape(v))) return null;
    if (qs[0] != 1 or qs[2] != 1 or qs[3] != BD or ks[0] != 1 or ks[3] != BD or bs[0] != 1 or bs[1] != 1) return null;
    const hq = qs[1];
    const hk = ks[1];
    // An input under 8 elements binds in `constant` space, where the kernel's `device int*` fails to compile.
    if (hk <= 0 or ratio <= 0 or bs[2] < 8 or @rem(hq, hk) != 0 or @divTrunc(hq, hk) > 32 or @rem(CH, ratio) != 0) return null;

    var owned_place: ?mlx.mlx_array = null;
    defer if (owned_place) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    const placed: c_int = if (live_end_opt != null) 1 else 0;
    var ns: c_int = @divTrunc(bs[2] * ratio + ratio - 1 + CH - 1, CH);
    var place_arg: mlx.mlx_array = undefined;
    if (live_end_opt) |le| {
        if (le.ctx == null or dead_end <= 0 or dead_end > ks[2] or max_dead < 0) return null;
        if (ks[2] - dead_end > MAX_PLACED_PAST_DEAD) return null;
        ns = placedSplits(bs[2], ratio, max_dead);
        var le1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(le1);
        try mlx.check(mlx.mlx_reshape(&le1, le, &[_]c_int{1}, 1, s));
        var le_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(le_i32);
        try mlx.check(mlx.mlx_astype(&le_i32, le1, .int32, s));
        const de_data = [_]i32{@intCast(dead_end)};
        const de1 = mlx.mlx_array_new_data(&de_data, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(de1);
        const parts_p = [_]mlx.mlx_array{ le_i32, de1 };
        const pvec = mlx.mlx_vector_array_new_data(&parts_p, 2);
        defer _ = mlx.mlx_vector_array_free(pvec);
        var cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, pvec, 0, s));
        owned_place = cat;
        place_arg = cat;
    } else {
        if (zero_place_arr == null) {
            const z = [_]i32{ 0, 0 };
            zero_place_arr = mlx.mlx_array_new_data(&z, &[_]c_int{2}, 1, .int32);
        }
        place_arg = zero_place_arr.?;
    }

    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));

    if (parts_kernel == null) {
        parts_kernel = try newKernel("msv_qsa_dec_parts", &.{ "q", "scl", "blocks", "k", "v", "place" }, &.{ "pacc", "pml" }, PARTS_SOURCE);
        merge_kernel = try newKernel("msv_qsa_dec_merge", &.{ "pacc", "pml" }, &.{"out"}, MERGE_SOURCE);
    }
    const c = try configsFor(.{ .n = 1, .hq = hq, .hk = hk, .kb = bs[2], .ratio = ratio, .ns = ns, .ch = CH, .placed = placed });

    const scl_data = [_]f32{attn_scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const ins = [_]mlx.mlx_array{ q_c, scl, b_c, k, v, place_arg };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts, parts_kernel.?, in_vec, c.parts, s));
    if (mlx.mlx_vector_array_size(parts) != 2) return error.MetalKernelBadOutputCount;
    var pacc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc);
    var pml = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml);
    try mlx.check(mlx.mlx_vector_array_get(&pacc, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml, parts, 1));

    const merge_in = [_]mlx.mlx_array{ pacc, pml };
    const merge_vec = mlx.mlx_vector_array_new_data(&merge_in, merge_in.len);
    defer _ = mlx.mlx_vector_array_free(merge_vec);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, merge_kernel.?, merge_vec, c.merge, s));
    if (mlx.mlx_vector_array_size(o) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, o, 0));
    return out;
}

/// `[N, Hq, 1, 256]` bf16 attention for `2..SLOTS_MAX` independent decode slots in one cooperative
/// 8 KiB threadgroup split pass (`CH = 128`) plus one shared `msv_qsa_dec_merge` pass. Each slot
/// binds its own strided dense bf16 KV view (`[1, Hk, kv_i, 256]`) and backing capacity `kv_caps[i]`.
pub fn attendSlots(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    ks: []const mlx.mlx_array,
    vs: []const mlx.mlx_array,
    kv_caps: []const c_int,
    blocks: []const mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    const n = ks.len;
    if (n < 2 or n > SLOTS_MAX or vs.len != n or kv_caps.len != n or blocks.len != n) return null;
    if (!mlx.streamIsGpu(s) or q.ctx == null) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_dtype(q) != .bfloat16) return null;
    const qs = mlx.getShape(q);
    if (qs[0] != @as(c_int, @intCast(n)) or qs[2] != 1 or qs[3] != BD) return null;
    const hq = qs[1];
    if (ks[0].ctx == null or vs[0].ctx == null or blocks[0].ctx == null) return null;
    if (mlx.mlx_array_ndim(ks[0]) != 4 or mlx.mlx_array_ndim(blocks[0]) != 3) return null;
    const k0s = mlx.getShape(ks[0]);
    const bs = mlx.getShape(blocks[0]);
    const hk = k0s[1];
    if (hk <= 0 or ratio <= 0 or bs[0] != 1 or bs[1] != 1 or bs[2] < 8) return null;
    if (@rem(hq, hk) != 0 or @divTrunc(hq, hk) > 32 or @rem(SLOTS_CH, ratio) != 0) return null;
    const ns = slotsSplits(bs[2], ratio);
    if (ns < 1 or ns > 512) return null;

    var meta: [3 + 2 * SLOTS_MAX]i32 = .{ hq, hk, bs[2] } ++ @as([2 * SLOTS_MAX]i32, @splat(0));
    var ins: [28]mlx.mlx_array = undefined;
    for (0..n) |i| {
        const ki = ks[i];
        const vi = vs[i];
        const bi = blocks[i];
        if (ki.ctx == null or vi.ctx == null or bi.ctx == null) return null;
        if (mlx.mlx_array_dtype(ki) != .bfloat16 or mlx.mlx_array_dtype(vi) != .bfloat16 or mlx.mlx_array_dtype(bi) != .int32) return null;
        if (mlx.mlx_array_ndim(ki) != 4 or mlx.mlx_array_ndim(vi) != 4 or mlx.mlx_array_ndim(bi) != 3) return null;
        const kis = mlx.getShape(ki);
        if (kis[0] != 1 or kis[1] != hk or kis[2] < 1 or kis[3] != BD or !std.mem.eql(c_int, kis, mlx.getShape(vi))) return null;
        if (!std.mem.eql(c_int, mlx.getShape(bi), bs)) return null;
        if (kv_caps[i] < kis[2] or mlx.mlx_array_size(ki) < 8 or mlx.mlx_array_size(vi) < 8) return null;
        inline for (.{ ki, vi }) |arr| {
            if (mlx.arrayStridesIfAvailable(arr)) |st| {
                if (st[3] != 1 or st[2] != BD or (hk > 1 and st[1] != @as(usize, @intCast(kv_caps[i])) * BD)) return null;
            }
        }
        meta[3 + 2 * i] = kis[2];
        meta[4 + 2 * i] = kv_caps[i];
        ins[3 + 2 * i] = ki;
        ins[4 + 2 * i] = vi;
    }
    for (n..SLOTS_MAX) |i| {
        ins[3 + 2 * i] = ks[0];
        ins[4 + 2 * i] = vs[0];
    }

    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));
    var b_st = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_st);
    const bvec = mlx.mlx_vector_array_new_data(blocks.ptr, n);
    defer _ = mlx.mlx_vector_array_free(bvec);
    try mlx.check(mlx.mlx_concatenate_axis(&b_st, bvec, 0, s));
    const scl_data = [_]f32{attn_scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const meta_arr = mlx.mlx_array_new_data(&meta, &[_]c_int{meta.len}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    ins[0] = q_c;
    ins[1] = scl;
    ins[2] = b_st;
    ins[27] = meta_arr;

    if (parts_slots_kernel == null) {
        parts_slots_kernel = try newKernel("msv_qsa_dec_parts_slots", &PARTS_SLOTS_INPUTS, &.{ "pacc", "pml" }, PARTS_SLOTS_SOURCE);
    }
    if (merge_kernel == null) {
        merge_kernel = try newKernel("msv_qsa_dec_merge", &.{ "pacc", "pml" }, &.{"out"}, MERGE_SOURCE);
    }
    const c = try configsFor(.{ .n = @intCast(n), .hq = hq, .hk = hk, .kb = bs[2], .ratio = ratio, .ns = ns, .ch = SLOTS_CH, .placed = 0 });

    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts, parts_slots_kernel.?, in_vec, c.parts, s));
    if (mlx.mlx_vector_array_size(parts) != 2) return error.MetalKernelBadOutputCount;
    var pacc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc);
    var pml = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml);
    try mlx.check(mlx.mlx_vector_array_get(&pacc, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml, parts, 1));

    const merge_in = [_]mlx.mlx_array{ pacc, pml };
    const merge_vec = mlx.mlx_vector_array_new_data(&merge_in, merge_in.len);
    defer _ = mlx.mlx_vector_array_free(merge_vec);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, merge_kernel.?, merge_vec, c.merge, s));
    if (mlx.mlx_vector_array_size(o) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, o, 0));
    return out;
}

const testing = std.testing;

fn randomBf16(s: mlx.mlx_stream, shape: []const c_int, seed: u64) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_random_normal(&f, shape.ptr, shape.len, .float32, 0.0, 1.0, key, s));
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_astype(&b, f, .bfloat16, s));
    return b;
}

fn hostF32(s: mlx.mlx_stream, a: mlx.mlx_array) !struct { arr: mlx.mlx_array, data: []const f32 } {
    var f = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const p = mlx.mlx_array_data_float32(f) orelse return error.Unreadable;
    return .{ .arr = f, .data = p[0..mlx.mlx_array_size(f)] };
}

test "qsa decode: the one-token kernel is no worse than the masked SDPA against the f64 truth" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const mask_mod = @import("mask.zig");
    const s = mlx.gpuStream();
    const hq: usize = 24;
    const hk: usize = 2;
    const gqa = hq / hk;
    const kb: usize = 512;
    const ratio: usize = 4;
    const cap: usize = 12288;
    const scale: f32 = 1.0 / 16.0;
    var prng = std.Random.DefaultPrng.init(0xDEC0DE);
    const rnd = prng.random();
    const kvs = [_]usize{ 2052, 2055, 4099, 8076, 8103, 11000 };
    for (kvs, 0..) |kv, case| {
        const q = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), 1, BD }, 100 + case);
        defer _ = mlx.mlx_array_free(q);
        const kfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(cap), BD }, 200 + case);
        defer _ = mlx.mlx_array_free(kfull);
        const vfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(cap), BD }, 300 + case);
        defer _ = mlx.mlx_array_free(vfull);
        // The cache views a decode step sees: a leading slice of a larger buffer.
        var kview = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kview);
        var vview = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vview);
        const lo = [_]c_int{ 0, 0, 0, 0 };
        const hi = [_]c_int{ 1, @intCast(hk), @intCast(kv), BD };
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&kview, kfull, &lo, 4, &hi, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&vview, vfull, &lo, 4, &hi, 4, &st, 4, s));

        const nb = kv / ratio;
        const pool = try testing.allocator.alloc(i32, nb);
        defer testing.allocator.free(pool);
        for (pool, 0..) |*p, i| p.* = @intCast(i);
        rnd.shuffle(i32, pool);
        const sel = try testing.allocator.dupe(i32, pool[0..kb]);
        defer testing.allocator.free(sel);
        std.mem.sort(i32, sel, {}, std.sort.asc(i32));
        const blocks = mlx.mlx_array_new_data(sel.ptr, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);

        // f64 truth over the same bf16 values.
        const qh = try hostF32(s, q);
        defer _ = mlx.mlx_array_free(qh.arr);
        const kh = try hostF32(s, kview);
        defer _ = mlx.mlx_array_free(kh.arr);
        const vh = try hostF32(s, vview);
        defer _ = mlx.mlx_array_free(vh.arr);
        var pos_list: std.ArrayList(usize) = .empty;
        defer pos_list.deinit(testing.allocator);
        for (sel) |b| for (0..ratio) |r| try pos_list.append(testing.allocator, @as(usize, @intCast(b)) * ratio + r);
        var t = nb * ratio;
        while (t < kv) : (t += 1) try pos_list.append(testing.allocator, t);
        const truth = try testing.allocator.alloc(f64, hq * BD);
        defer testing.allocator.free(truth);
        const sc = try testing.allocator.alloc(f64, pos_list.items.len);
        defer testing.allocator.free(sc);
        for (0..hq) |h| {
            const g = h / gqa;
            var mx: f64 = -std.math.inf(f64);
            for (pos_list.items, 0..) |pos, i| {
                var dot: f64 = 0;
                for (0..BD) |d| dot += @as(f64, qh.data[h * BD + d]) * @as(f64, kh.data[(g * kv + pos) * BD + d]);
                sc[i] = dot * scale;
                mx = @max(mx, sc[i]);
            }
            var z: f64 = 0;
            for (sc) |*x| {
                x.* = @exp(x.* - mx);
                z += x.*;
            }
            for (0..BD) |d| {
                var o: f64 = 0;
                for (pos_list.items, 0..) |pos, i| o += sc[i] * @as(f64, vh.data[(g * kv + pos) * BD + d]);
                truth[h * BD + d] = o / z;
            }
        }

        const got = (try attend(s, q, kview, vview, blocks, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got);
        const mask = try mask_mod.qsaMaskFromBlocks(s, blocks, @intCast(kv), @intCast(ratio));
        defer _ = mlx.mlx_array_free(mask);
        const stock = try mask_mod.qsaMaskArm(s, q, kview, vview, scale, mask);
        defer _ = mlx.mlx_array_free(stock);
        const gh = try hostF32(s, got);
        defer _ = mlx.mlx_array_free(gh.arr);
        const sh = try hostF32(s, stock);
        defer _ = mlx.mlx_array_free(sh.arr);
        try testing.expectEqual(hq * BD, gh.data.len);
        var e_got: f64 = 0;
        var e_stock: f64 = 0;
        var n_truth: f64 = 0;
        for (truth, 0..) |tv, i| {
            try testing.expect(std.math.isFinite(gh.data[i]));
            e_got += (@as(f64, gh.data[i]) - tv) * (@as(f64, gh.data[i]) - tv);
            e_stock += (@as(f64, sh.data[i]) - tv) * (@as(f64, sh.data[i]) - tv);
            n_truth += tv * tv;
        }
        const rms_got = @sqrt(e_got / @as(f64, @floatFromInt(truth.len)));
        const rms_stock = @sqrt(e_stock / @as(f64, @floatFromInt(truth.len)));
        const rms_truth = @sqrt(n_truth / @as(f64, @floatFromInt(truth.len)));
        std.debug.print("[qsa-dec parity] kv={d} rms_err kernel={e:.3} stock={e:.3} (truth rms {e:.3})\n", .{ kv, rms_got, rms_stock, rms_truth });
        try testing.expect(rms_got <= rms_stock * 1.15);
        try testing.expect(rms_got < rms_truth * 0.02);
    }
}

test "qsa decode: lazy strided q and blocks views match contiguous reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hq: usize = 24;
    const hk: usize = 2;
    const kv: usize = 128;
    const ratio: usize = 4;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;

    // Transposed q [1, hq, 256, 1] -> [1, hq, 1, 256] (unevaluated: strides[-1] != 1 after eval)
    // and strided blocks [1, 1, kb * 2] :: 2 -> [1, 1, kb] (unevaluated).
    const q_src = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), BD, 1 }, 101);
    defer _ = mlx.mlx_array_free(q_src);
    var q_lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_lazy);
    try mlx.check(mlx.mlx_transpose_axes(&q_lazy, q_src, &[_]c_int{ 0, 1, 3, 2 }, 4, s));

    const k = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 202);
    defer _ = mlx.mlx_array_free(k);
    const v = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 303);
    defer _ = mlx.mlx_array_free(v);

    var b_raw: [kb * 2]i32 = undefined;
    for (0..kb) |i| {
        b_raw[2 * i] = @intCast(i * 2);
        b_raw[2 * i + 1] = 9999;
    }
    const b_src = mlx.mlx_array_new_data(&b_raw, &[_]c_int{ 1, 1, @intCast(kb * 2) }, 3, .int32);
    defer _ = mlx.mlx_array_free(b_src);
    var b_lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_lazy);
    try mlx.check(mlx.mlx_slice(&b_lazy, b_src, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 1, @intCast(kb * 2) }, 3, &[_]c_int{ 1, 1, 2 }, 3, s));

    const got = (try attend(s, q_lazy, k, v, b_lazy, @intCast(ratio), scale)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(got);
    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q_lazy, false, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, b_lazy, false, s));
    const want = (try attend(s, q_c, k, v, b_c, @intCast(ratio), scale)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(want);

    const gh = try hostF32(s, got);
    defer _ = mlx.mlx_array_free(gh.arr);
    const wh = try hostF32(s, want);
    defer _ = mlx.mlx_array_free(wh.arr);
    for (gh.data, wh.data) |g_val, w_val| try testing.expectEqual(w_val, g_val);
}

test "qsa decode placed: matches float64 truth over live blocks and live tail, excluding dead range" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hq: usize = 16;
    const hk: usize = 2;
    const gqa = hq / hk;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;
    const Case = struct { ratio: usize, kv: usize, live_end: usize, dead_end: usize, max_dead: c_int };
    for ([_]Case{
        .{ .ratio = 4, .kv = 130, .live_end = 121, .dead_end = 124, .max_dead = 8 },
        .{ .ratio = 4, .kv = 132, .live_end = 120, .dead_end = 126, .max_dead = 8 },
        .{ .ratio = 4, .kv = 129, .live_end = 124, .dead_end = 124, .max_dead = 8 },
        // Ratio 16 with full dead range (8) + max past dead (16): tail is 39 rows (> 32, crosses into an extra split).
        .{ .ratio = 16, .kv = 551, .live_end = 527, .dead_end = 535, .max_dead = 8 },
    }, 0..) |cs, ci| {
        const ratio = cs.ratio;
        const q = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), 1, BD }, 300 + ci);
        defer _ = mlx.mlx_array_free(q);
        const k = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(cs.kv), BD }, 400 + ci);
        defer _ = mlx.mlx_array_free(k);
        const v = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(cs.kv), BD }, 500 + ci);
        defer _ = mlx.mlx_array_free(v);
        const nb = cs.live_end / ratio;
        var sel: [kb]i32 = undefined;
        for (&sel, 0..) |*b, idx| b.* = @intCast((idx * nb) / kb);
        const blocks = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const le_arr = mlx.mlx_array_new_int(@intCast(cs.live_end));
        defer _ = mlx.mlx_array_free(le_arr);

        const qh = try hostF32(s, q);
        defer _ = mlx.mlx_array_free(qh.arr);
        const kh = try hostF32(s, k);
        defer _ = mlx.mlx_array_free(kh.arr);
        const vh = try hostF32(s, v);
        defer _ = mlx.mlx_array_free(vh.arr);

        var pos_list: std.ArrayList(usize) = .empty;
        defer pos_list.deinit(testing.allocator);
        for (sel) |b| for (0..ratio) |r| try pos_list.append(testing.allocator, @as(usize, @intCast(b)) * ratio + r);
        var t = nb * ratio;
        while (t < cs.kv) : (t += 1) {
            if (t >= cs.live_end and t < cs.dead_end) continue;
            try pos_list.append(testing.allocator, t);
        }
        const truth = try testing.allocator.alloc(f64, hq * BD);
        defer testing.allocator.free(truth);
        const sc = try testing.allocator.alloc(f64, pos_list.items.len);
        defer testing.allocator.free(sc);
        for (0..hq) |h| {
            const g = h / gqa;
            var mx: f64 = -std.math.inf(f64);
            for (pos_list.items, 0..) |pos, i| {
                var dot: f64 = 0;
                for (0..BD) |d| dot += @as(f64, qh.data[h * BD + d]) * @as(f64, kh.data[(g * cs.kv + pos) * BD + d]);
                sc[i] = dot * scale;
                mx = @max(mx, sc[i]);
            }
            var z: f64 = 0;
            for (sc) |*x| {
                x.* = @exp(x.* - mx);
                z += x.*;
            }
            for (0..BD) |d| {
                var o: f64 = 0;
                for (pos_list.items, 0..) |pos, i| o += sc[i] * @as(f64, vh.data[(g * cs.kv + pos) * BD + d]);
                truth[h * BD + d] = o / z;
            }
        }
        const got = (try attendPlaced(s, q, k, v, blocks, @intCast(ratio), scale, le_arr, @intCast(cs.dead_end), cs.max_dead)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got);
        const gh = try hostF32(s, got);
        defer _ = mlx.mlx_array_free(gh.arr);
        var e_got: f64 = 0;
        var n_truth: f64 = 0;
        for (truth, 0..) |tv, i| {
            try testing.expect(std.math.isFinite(gh.data[i]));
            e_got += (@as(f64, gh.data[i]) - tv) * (@as(f64, gh.data[i]) - tv);
            n_truth += tv * tv;
        }
        const rms_got = @sqrt(e_got / @as(f64, @floatFromInt(truth.len)));
        const rms_truth = @sqrt(n_truth / @as(f64, @floatFromInt(truth.len)));
        std.debug.print("[qsa-dec placed] ratio={d} kv={d} live={d} dead={d} rms_err={e:.3} (truth {e:.3})\n", .{ ratio, cs.kv, cs.live_end, cs.dead_end, rms_got, rms_truth });
        try testing.expect(rms_got < rms_truth * 0.02);
    }
}
